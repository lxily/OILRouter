"""Separate training examples from a read-only response cache for held-out requests."""

import json
import os
import sys
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from scipy import sparse

from .assets import benchmark_assets
from .features import fields, lexical, representations
from .storage import CACHE, LOCAL, RESPONSES, SEEDS, SIZE, TRACK, digest, write_json


def official():
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    sys.path.insert(0, str(LOCAL / "upstream"))
    from baselines.data_loader import BaselineDataLoader
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    loader = BaselineDataLoader(config_path=str(LOCAL / "upstream" / TRACK))
    loader.results_dir = LOCAL / "bench"
    return loader


def index_records(records, models):
    """Index prompt variants and eligible IDs without inspecting scores or costs."""
    by_id = defaultdict(dict)
    seen = set()
    for r in records:
        key = (r.dataset_id, r.split, r.record_index, r.prompt)
        source = (*key[:3], r.model_name)
        if source in seen:
            raise ValueError("Duplicate model at the same source key")
        seen.add(source)
        by_id[key][r.model_name] = r
    keys = list(by_id)
    if len({(d, p) for d, _, _, p in keys}) != len(keys):
        raise ValueError("Ambiguous prompt repeated under different source indices")
    available = np.array([[m in row for m in models] for row in by_id.values()], dtype=bool)
    return keys, by_id, available


def training_arrays(keys, by_id, models):
    """Materialize outcomes only for the training keys passed by this seed's splitter."""
    col = {name: j for j, name in enumerate(models)}
    scores = np.full((len(keys), len(models)), np.nan)
    costs = scores.copy()
    available = np.zeros_like(scores, dtype=bool)
    for i, key in enumerate(keys):
        for model, r in by_id[key].items():
            j = col[model]
            scores[i, j], costs[i, j] = r.score, r.cost
            available[i, j] = True
    if not (np.isfinite(scores[available]).all() and np.isfinite(costs[available]).all()):
        raise ValueError("Non-finite value on an existing model record")
    if (scores[available] < 0).any() or (scores[available] > 1).any():
        raise ValueError("Scores outside [0,1]")
    return scores, costs


def split(keys, train, test):
    def key(r):
        return r.dataset_id, r.split, r.record_index, r.prompt

    fit = {key(r) for r in train}
    held = {key(r) for r in test}
    if fit | held != set(keys) or {k[3] for k in fit} & {k[3] for k in held}:
        raise ValueError("Incomplete split or prompt overlap")
    # Quarantine training variants of ambiguous source IDs, never drop a test prompt.
    ids = {k[:3] for k in held}
    excluded = {k for k in fit if k[:3] in ids}
    return (
        np.array([i for i, k in enumerate(keys) if k in fit and k not in excluded]),
        np.array([i for i, k in enumerate(keys) if k in held]),
        sorted(k[:3] for k in excluded),
    )


def clean(raw):
    """Retain only the selected model's own visible text, never user or tool messages."""
    if type(raw) is str:
        return raw
    if type(raw) is not list:
        return ""
    return "\n".join(
        m["content"]
        for m in raw
        if isinstance(m, dict)
        and m.get("role") == "assistant"
        and isinstance(m.get("content"), str)
        and m["content"].strip()
        and not m.get("tool")
    )


def save_responses(seed, keys, by_id, names, train, held):
    """Training uses train.jsonl. The evaluator can seek a single paid response."""
    folder = RESPONSES / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    base = CACHE / str(seed)
    with (folder / "train.jsonl").open("wb") as f:
        for i in train:
            table = by_id[keys[i]]
            replies = [table[name].raw_output if name in table else "" for name in names]
            f.write(json.dumps([keys[i][3], replies], ensure_ascii=False).encode("utf-8") + b"\n")
    write_json(folder / "prompts.json", [keys[i][3] for i in held])
    # Keep the response cache private to the evaluator. The public callback
    # serves one already-selected candidate at a time, after logging its ID.
    offsets = np.full((len(held), len(names), 2), -1, np.int64)
    with (folder / "replay.bin").open("wb") as f:
        for j, i in enumerate(held):
            for k, name in enumerate(names):
                if name in by_id[keys[i]]:
                    raw = by_id[keys[i]][name].raw_output.encode("utf-8")
                    offsets[j, k] = f.tell(), len(raw)
                    f.write(raw)
    np.save(folder / "offsets.npy", offsets)
    files = {
        p: digest(folder / p) for p in ("train.jsonl", "prompts.json", "replay.bin", "offsets.npy")
    }
    write_json(
        folder / "adapter.json", dict(seed=seed, base=digest(base / "split.json"), files=files)
    )


def prepare():
    benchmark_assets()
    loader = official()
    names = loader.filters["models"]
    # Preserve official iteration order for the prompt split. Discard judge text.
    records = []
    for record in loader.load_records_iter():
        record.prediction = record.ground_truth = record.origin_query = ""
        record.raw_output = clean(record.raw_output)
        records.append(record)
    keys, by_id, allowed = index_records(records, names)
    if (
        len(records) != 161520
        or len(keys) != 12448
        or len(names) != 13
        or set(names) != {r.model_name for r in records}
        or {k[0] for k in keys} != set(loader.filters["datasets"])
    ):
        raise ValueError("Wrong dataset or model coverage")
    prompts = [k[3] for k in keys]
    x = representations(prompts)
    words, style = lexical(prompts)
    tags = fields(prompts)
    for seed in SEEDS:
        tr, te = loader.split_by_dataset_then_prompt(
            records, train_ratio=0.7, random_seed=seed, ood_datasets=[]
        )
        fit, held, excluded = split(keys, tr, te)
        if len(held) != SIZE:
            raise ValueError("Unexpected held-out size")
        y, cost = training_arrays([keys[i] for i in fit], by_id, names)
        folder = CACHE / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(
            folder / "train.npz",
            seed=seed,
            models=names,
            x=x[fit],
            tags=tags[fit],
            style=style[fit],
            task=[keys[i][0] for i in fit],
            available=allowed[fit],
            y=y,
            cost=cost,
        )
        sparse.save_npz(folder / "lexical.npz", words[fit], compressed=False)
        np.savez(
            folder / "query.npz",
            x=x[held],
            tags=tags[held],
            style=style[held],
            available=allowed[held],
        )
        sparse.save_npz(folder / "query_words.npz", words[held], compressed=False)
        joins = [keys[i][:3] for i in held]
        write_json(folder / "join.json", joins)
        write_json(
            folder / "split.json",
            {
                "seed": seed,
                "train": len(fit),
                "held": len(held),
                "excluded": excluded,
                "collisions": [k for k, n in Counter(joins).items() if n > 1],
                "split_hash": sha256(
                    b"".join(sha256(prompts[i].encode()).digest() for i in held)
                ).hexdigest(),
                "files": {
                    k: digest(folder / k)
                    for k in (
                        "train.npz",
                        "lexical.npz",
                        "query.npz",
                        "query_words.npz",
                        "join.json",
                    )
                },
            },
        )
        save_responses(seed, keys, by_id, names, fit, held)
        print(
            f"Seed {seed}  train {len(fit)}  test {len(held)}  excluded {len(excluded)}", flush=True
        )
