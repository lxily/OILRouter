"""Official splits. Only the preparation process can see complete benchmark rows."""

import hashlib
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .assets import benchmark_assets
from .common import DATA, LOCAL, OUT, SEEDS, SNAPSHOT, TRACK, UPSTREAM, write_json


@dataclass(frozen=True)
class Training:
    x: np.ndarray
    task: np.ndarray
    y: np.ndarray
    cost: np.ndarray
    available: np.ndarray
    ref: int

    def take(self, rows):
        return Training(
            self.x[rows],
            self.task[rows],
            self.y[rows],
            self.cost[rows],
            self.available[rows],
            self.ref,
        )


def task_weights(tasks):
    _, labels, counts = np.unique(tasks, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[labels])


def reference(available, ref):
    if not available.any(axis=1).all():
        raise ValueError("Question without any eligible model")
    return np.where(available[:, ref], ref, available.argmax(axis=1))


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


def compact_records(loader):
    # Keep the official iteration order and every field used for splitting.
    records = []
    for r in loader.load_records_iter():
        r.raw_output = r.prediction = r.ground_truth = r.origin_query = ""
        records.append(r)
    return records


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


def split_masks(keys, test_records):
    pairs = {(r.dataset_id, r.prompt) for r in test_records}
    test = np.array([(d, p) in pairs for d, _, _, p in keys])
    testids = {k[:3] for k, b in zip(keys, test) if b}
    train = np.array([k[:3] not in testids for k in keys])
    if test.sum() != len(pairs) or (train & test).any():
        raise ValueError("Split keys mismatch")
    if {k[3] for k, b in zip(keys, train) if b} & {k[3] for k, b in zip(keys, test) if b}:
        raise ValueError("Prompt leakage")
    return train, test


def prepare():
    benchmark_assets()
    loader = official()
    models = loader.filters["models"]
    records = compact_records(loader)
    if (
        len(records) != 161520
        or len(models) != 13
        or {r.model_name for r in records} != set(models)
        or {r.dataset_id for r in records} != set(loader.filters["datasets"])
    ):
        raise ValueError(f"Unexpected data coverage ({len(records)} records), check UTF-8 mode")
    keys, by_id, available = index_records(records, models)
    if len(keys) != 12448:
        raise ValueError(f"Unexpected number of grouped prompts: {len(keys)}")
    tasks = np.array([k[0] for k in keys])
    duplicates = [k for k, count in Counter(k[:3] for k in keys).items() if count > 1]
    audit = {
        "upstream": UPSTREAM,
        "snapshot": SNAPSHOT,
        "records": len(records),
        "prompts": len(keys),
        "collisions": duplicates,
        "seeds": {},
        "models": models,
    }
    write_json(DATA / "prompts.json", [k[3] for k in keys])
    write_json(DATA / "models.json", models)
    for seed in SEEDS:
        official_train, heldout = loader.split_by_dataset_then_prompt(
            records, train_ratio=0.7, random_seed=seed, ood_datasets=[]
        )
        train, test = split_masks(keys, heldout)
        if test.sum() != 3738:
            raise ValueError(f"Unexpected test coverage for {seed}: {test.sum()}")
        folder = DATA / str(seed)
        folder.mkdir(exist_ok=True)
        tr, te = np.flatnonzero(train), np.flatnonzero(test)
        fit_keys = [keys[i] for i in tr]
        if not set(fit_keys).issubset(
            {(r.dataset_id, r.split, r.record_index, r.prompt) for r in official_train}
        ):
            raise ValueError("Unexpected training key outside official train split")
        y, cost = training_arrays(fit_keys, by_id, models)
        np.savez(
            folder / "train.npz",
            rows=tr,
            task=tasks[tr],
            y=y,
            cost=cost,
            available=available[tr],
        )
        # An inference batch carries neither labels nor source metadata.
        np.savez(folder / "queries.npz", rows=te, available=available[te])
        write_json(folder / "join.json", [keys[i][:3] for i in te])
        fingerprint = hashlib.sha256(
            b"".join(hashlib.sha256(keys[i][3].encode()).digest() for i in te)
        ).hexdigest()
        audit["seeds"][seed] = {
            "train": len(tr),
            "test": len(te),
            "excluded": len(keys) - len(tr) - len(te),
            "split_hash": fingerprint,
            "test_tasks": dict(Counter(tasks[te])),
        }
        print(
            f"Seed {seed}: train={len(tr)}, test={len(te)}, excluded={len(keys) - len(tr) - len(te)}"
        )
    write_json(OUT / "audit.json", audit)


if __name__ == "__main__":
    prepare()
