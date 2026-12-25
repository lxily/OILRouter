"""Freeze before inference. Stream the complete ordered call logs to a local archive."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from granopt.common import (ARCHIVE_HASH, DIST, ENCODER, SEEDS, SNAPSHOT, UPSTREAM,
                            digest, read_json, write_json)
from granopt_v26.learner import Features
from granopt_v27.prepare import CACHE, SIZE
from granopt_v27.predict import Batch
from granopt_v35.prepare import HOME
from .config import Catalog
from .fit import RUN
from .inventory import FILES, source
from .policy import compromise, frontier
from .train import evidence

DEST = DIST / "v36"
LOCK = RUN / "frozen.json"
ARCHIVE = DEST / "submission.zip"


def hashes():
    return {k: digest(source(k)) for k in FILES}


def seed_state(cfg, seed):
    folder = RUN / str(seed)
    model, policy = (read_json(folder / f"{name}.json") for name in ("model", "policy"))
    if policy["seed"] != seed or policy["source"] != evidence(seed, model):
        raise ValueError("Stale training results")
    choices = np.asarray(policy["choices"])
    if (choices.shape != (len(model["trees"]), len(cfg.rates), 2)
            or choices.dtype.kind != "i" or (choices < 0).any()
            or (choices >= [len(cfg.profiles), len(cfg.rates)]).any()):
        raise ValueError("Invalid adaptive choices")
    names = list(cfg.points)
    q, c = ([policy["validation"][name][key] for name in names] for key in ("accuracy", "usd"))
    presets = {k: names[compromise(q, c, w)] for k, w in cfg.spec["preferences"].items()}
    if policy["frontier"] != [names[i] for i in frontier(q, c)] or policy["presets"] != presets:
        raise ValueError("Training preference mismatch")
    return dict(**model["source"], model=policy["source"]["model"], policy=digest(folder / "policy.json"),
                presets=presets, training_frontier=len(policy["frontier"]))


def freeze():
    before = hashes()
    cfg = Catalog.load()
    seeds = {str(s): seed_state(cfg, s) for s in SEEDS}
    names = seeds[str(SEEDS[0])]["models"]
    if before != hashes() or any(a["models"] != names for a in seeds.values()):
        raise ValueError("Inconsistent training artifacts")
    write_json(LOCK, dict(router="OILRouter", protocol="cascade", version="v36.0",
               track="Performance-Cost", source=before, upstream=UPSTREAM, data=SNAPSHOT,
               archive_sha256=ARCHIVE_HASH, encoder=ENCODER, train_ratio=.7, models=names,
               seeds=seeds, settings=cfg.spec, configurations=cfg.names, default=cfg.spec["default"],
               training="V36 fits predictors and selects policies independently within each seed's "
                        "training split. The full configuration grid is frozen before export."))
    print("Frozen", len(cfg.names), "configurations for all five seeds", digest(LOCK), flush=True)


def frozen(seeds=SEEDS):
    state = read_json(LOCK)
    cfg = Catalog.load()
    if (state["source"] != hashes() or state["settings"] != cfg.spec
            or state["configurations"] != cfg.names or state["default"] != cfg.spec["default"]
            or set(state["seeds"]) != set(map(str, SEEDS))):
        raise ValueError("Changed source or settings after freeze")
    for seed in seeds:
        if seed not in SEEDS or seed_state(cfg, seed) != state["seeds"][str(seed)]:
            raise ValueError("Changed training artifacts")
    return state


def inputs(state, seed):
    """No held-out prompts, joins or model replies are opened by fit, select or freeze."""
    base, home = CACHE / str(seed), HOME / str(seed)
    split = read_json(base / "split.json")
    train = state["seeds"][str(seed)]
    adapter = read_json(home / "adapter.json")
    if (split["seed"] != seed or split["train"] != train["train"] or split["held"] != SIZE
            or any(split["files"][k] != h for k, h in train["inputs"].items())
            or any(digest(base / k) != split["files"][k] for k in ("query.npz", "query_words.npz", "join.json"))
            or adapter["seed"] != seed or adapter["base"] != digest(base / "split.json")
            or any(digest(home / k) != adapter["files"][k]
                   for k in ("train.jsonl", "prompts.json", "replay.bin", "offsets.npy"))):
        raise ValueError("Changed split or response cache")
    with np.load(base / "query.npz") as data:
        if set(data.files) != {"x", "style", "tags", "available"} or len(data["x"]) != SIZE:
            raise ValueError("Unexpected inference inputs")
        x = Features.make(data["x"], sparse.load_npz(base / "query_words.npz"), data["style"])
        query = Batch(x, data["tags"], data["available"])
    prompts = read_json(home / "prompts.json")
    joins = read_json(base / "join.json")
    offsets = np.load(home / "offsets.npy")
    np.testing.assert_array_equal(offsets[:, :, 0] >= 0, query.available)
    fingerprint = hashlib.sha256(b"".join(hashlib.sha256(p.encode()).digest() for p in prompts))
    if (fingerprint.hexdigest() != split["split_hash"] or len(prompts) != SIZE or len(joins) != SIZE
            or len(set(map(tuple, joins))) != SIZE - len(split["collisions"])):
        raise ValueError("Prompt order or identifiers changed")
    return query, prompts, joins, offsets, split


def generate(state, seed, audit):
    from .router import Router
    router = Router(seed, state)
    query, prompts, joins, offsets, split = inputs(state, seed)
    groups, plans = router.predict(query)
    collision = set(map(tuple, split["collisions"]))
    seen = set()
    with (HOME / str(seed) / "replay.bin").open("rb") as cache:
        for i, (task, part, index) in enumerate(joins):
            def fetch(j):
                start, length = map(int, offsets[i, j])
                if min(start, length) < 0:
                    raise ValueError("Ineligible response requested")
                cache.seek(start)
                return cache.read(length).decode("utf-8")

            allowed = query.available[i]
            row = [p.row(i) for p in plans]
            routes = router.replay(groups[i], row, prompts[i], allowed, fetch, router.names)
            ambiguous = (task, part, index) in collision
            standalone = None
            if audit and i % 127 == 0:
                single, alone = router.predict(query.take(np.array([i])))
                if single[0] != groups[i]:
                    raise ValueError("Batch-dependent assignment")
                for p, arrays in zip(alone, row, strict=True):
                    for a, b in zip(p.row(0), arrays, strict=True):
                        np.testing.assert_allclose(a, b, rtol=2.e-5, atol=1.e-6)
                standalone = router.replay(single[0], [p.row(0) for p in alone],
                                           prompts[i], allowed, fetch, router.names)
            for k, (name, (answer, calls)) in enumerate(zip(router.names, routes, strict=True)):
                if answer not in calls or not all(allowed[j] for j in calls):
                    raise ValueError("Invalid calls")
                if standalone is not None and next(standalone) != (answer, calls):
                    raise ValueError("Batch size changed the paid trace")
                if audit and (ambiguous or (i % 127 == 0 and k % 41 == 0)):
                    independent = router.replay(groups[i], row, prompts[i], allowed, fetch, [name])
                    if next(independent) != (answer, calls):
                        raise ValueError("Standalone replay differs")
                if ambiguous:
                    key = task, part, index, answer, name
                    if key in seen:
                        raise ValueError("Ambiguous decision")
                    seen.add(key)
                yield dict(seed=seed, dataset=task, index=index, split=part, config=name,
                           model=router.models[answer], calls=[router.models[j] for j in calls])


def segment(job):
    seed, state, folder = job
    checksum = hashlib.sha256()
    count = size = 0
    with threadpool_limits(1), (Path(folder) / str(seed)).open("wb") as stream:
        for record in generate(state, seed, state.get("audit", False)):
            prefix = b"[\n" if not count and seed == SEEDS[0] else b",\n"
            block = prefix + json.dumps(record, separators=(",", ":")).encode("utf-8")
            stream.write(block)
            checksum.update(block)
            count += 1
            size += len(block)
        if seed == SEEDS[-1]:
            stream.write(b"\n]\n")
            checksum.update(b"\n]\n")
            size += 3
    if count != SIZE * len(state["configurations"]):
        raise ValueError("Incomplete decisions")
    print("Checked" if state.get("audit") else "Exported", seed, count, flush=True)
    return dict(seed=seed, count=count, size=size, sha256=checksum.hexdigest())


def segments(state, temp, workers, audit=False):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(seed, dict(state, audit=audit), temp) for seed in SEEDS]
        return list(pool.map(segment, jobs))


def entry(name):
    info = ZipInfo(name, (2026, 12, 25, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    return info


def export(workers):
    state = frozen()
    lock = digest(LOCK)
    DEST.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=DEST) as temp:
        parts = segments(state, temp, workers)
        checksum = hashlib.sha256()
        path = Path(temp) / "candidate.zip"
        with ZipFile(path, "w") as z:
            for name in FILES:
                z.writestr(entry(name), source(name).read_bytes())
            with z.open(entry("results/decisions.json"), "w", force_zip64=True) as dst:
                for info in parts:
                    with (Path(temp) / str(info["seed"])).open("rb") as src:
                        while block := src.read(2**20):
                            dst.write(block)
                            checksum.update(block)
            meta = dict(**state, frozen_sha256=lock, rows=sum(p["count"] for p in parts),
                        decisions_sha256=checksum.hexdigest(), segments=parts,
                        splits={str(s): read_json(CACHE / str(s) / "split.json") for s in SEEDS})
            z.writestr(entry("manifest.json"), json.dumps(meta, sort_keys=True, indent=2).encode() + b"\n")
        if lock != digest(LOCK) or state != frozen():
            raise ValueError("Changed state during export")
        path.replace(ARCHIVE)
    (DEST / "SHA256SUMS").write_text(f"{digest(ARCHIVE)}  submission.zip\n", encoding="ascii")
    print("Packed", meta["rows"], "decisions", flush=True)


def check(workers):
    state = frozen()
    if digest(ARCHIVE) != (DEST / "SHA256SUMS").read_text().split()[0]:
        raise ValueError("Archive hash mismatch")
    with ZipFile(ARCHIVE) as z:
        meta = json.loads(z.read("manifest.json"))
        if (sorted(z.namelist()) != sorted([*FILES, "manifest.json", "results/decisions.json"])
                or any(meta[k] != v for k, v in state.items()) or meta["frozen_sha256"] != digest(LOCK)
                or any(hashlib.sha256(z.read(k)).hexdigest() != v for k, v in state["source"].items())
                or meta["splits"] != {str(s): read_json(CACHE / str(s) / "split.json") for s in SEEDS}):
            raise ValueError("Invalid manifest or source")
        with TemporaryDirectory(dir=DEST) as temp:
            parts = segments(state, temp, workers, audit=True)
            if parts != meta["segments"] or sum(p["count"] for p in parts) != meta["rows"]:
                raise ValueError("Regenerated segments differ")
            checksum = hashlib.sha256()
            with z.open("results/decisions.json") as data:
                for info in parts:
                    with (Path(temp) / str(info["seed"])).open("rb") as expected:
                        while block := expected.read(2**20):
                            if data.read(len(block)) != block:
                                raise ValueError("Replay mismatch")
                            checksum.update(block)
                if data.read(1) or checksum.hexdigest() != meta["decisions_sha256"]:
                    raise ValueError("Wrong file length or checksum")
    print(f"Verified {meta['rows']:,} V36 decisions.", flush=True)
