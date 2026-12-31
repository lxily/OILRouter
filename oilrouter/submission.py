"""Stream complete paid call logs to a single ZIP and audit the archived decisions."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from .manifest import FILES, LOCK, frozen
from .model.experts import Features
from .model.prediction import Batch
from .storage import CACHE, DIST, RESPONSES, ROOT, SEEDS, SIZE, digest, read_json

ARCHIVE = DIST / "submission.zip"


def inputs(state, seed):
    """No held-out prompts, joins or model replies are opened by fit, select or freeze."""
    base, home = CACHE / str(seed), RESPONSES / str(seed)
    split = read_json(base / "split.json")
    train = state["seeds"][str(seed)]
    adapter = read_json(home / "adapter.json")
    if (
        split["seed"] != seed
        or split["train"] != train["train"]
        or split["held"] != SIZE
        or any(split["files"][k] != h for k, h in train["inputs"].items())
        or any(
            digest(base / k) != split["files"][k]
            for k in ("query.npz", "query_words.npz", "join.json")
        )
        or adapter["seed"] != seed
        or adapter["base"] != digest(base / "split.json")
        or any(
            digest(home / k) != adapter["files"][k]
            for k in ("train.jsonl", "prompts.json", "replay.bin", "offsets.npy")
        )
    ):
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
    if (
        fingerprint.hexdigest() != split["split_hash"]
        or len(prompts) != SIZE
        or len(joins) != SIZE
        or len(set(map(tuple, joins))) != SIZE - len(split["collisions"])
    ):
        raise ValueError("Prompt order or identifiers changed")
    return query, prompts, joins, offsets, split


def generate(state, seed, audit):
    from .router import Router

    router = Router(seed, state)
    query, prompts, joins, offsets, split = inputs(state, seed)
    batch, plans = router.predict(query)
    groups = batch.group
    collision = set(map(tuple, split["collisions"]))
    seen = set()
    with (RESPONSES / str(seed) / "replay.bin").open("rb") as cache:

        def reply(i, j):
            start, length = map(int, offsets[i, j])
            if min(start, length) < 0:
                raise ValueError("Ineligible response requested")
            cache.seek(start)
            return cache.read(length).decode("utf-8")

        block_size = 256
        for i, (task, part, index) in enumerate(joins):
            pos = i % block_size
            if not pos:
                block = slice(i, i + block_size)
                dynamic = router.search_block(
                    batch.take(block), prompts[block], lambda row, j: reply(block.start + row, j)
                )

            def fetch(j):
                return reply(i, j)

            allowed = query.available[i]
            row = [p.row(i) for p in plans]
            routes = router.replay(
                groups[i], row, prompts[i], allowed, fetch, router.names, dynamic, pos
            )
            ambiguous = (task, part, index) in collision
            standalone = None
            if audit and i % 127 == 0:
                single, alone = router.predict(query.take(np.array([i])))
                if single.group[0] != groups[i]:
                    raise ValueError("Batch-dependent assignment")
                for p, arrays in zip(alone, row, strict=True):
                    for a, b in zip(p.row(0), arrays, strict=True):
                        np.testing.assert_allclose(a, b, rtol=2.0e-5, atol=1.0e-6)
                standalone = router.replay(
                    single.group[0],
                    [p.row(0) for p in alone],
                    prompts[i],
                    allowed,
                    fetch,
                    router.names,
                    router.search_block(single, [prompts[i]], lambda r, j: fetch(j)),
                    0,
                )
            for k, (name, (answer, calls)) in enumerate(zip(router.names, routes, strict=True)):
                if answer not in calls or not all(allowed[j] for j in calls):
                    raise ValueError("Invalid calls")
                if standalone is not None and next(standalone) != (answer, calls):
                    raise ValueError("Batch size changed the paid trace")
                if audit and (ambiguous or (i % 127 == 0 and k % 41 == 0)):
                    isolated = batch.take(slice(i, i + 1))
                    if router.execute(isolated, prompts[i], fetch, name) != (answer, calls):
                        raise ValueError("Standalone replay differs")
                if ambiguous:
                    key = task, part, index, answer, name
                    if key in seen:
                        raise ValueError("Ambiguous decision")
                    seen.add(key)
                yield dict(
                    seed=seed,
                    dataset=task,
                    index=index,
                    split=part,
                    config=name,
                    model=router.models[answer],
                    calls=[router.models[j] for j in calls],
                )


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
    DIST.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=DIST) as temp:
        parts = segments(state, temp, workers)
        checksum = hashlib.sha256()
        path = Path(temp) / "candidate.zip"
        with ZipFile(path, "w") as z:
            for name in FILES:
                z.writestr(entry(name), (ROOT / name).read_bytes())
            with z.open(entry("results/decisions.json"), "w", force_zip64=True) as dst:
                for info in parts:
                    with (Path(temp) / str(info["seed"])).open("rb") as src:
                        while block := src.read(2**20):
                            dst.write(block)
                            checksum.update(block)
            meta = dict(
                **state,
                frozen_sha256=lock,
                rows=sum(p["count"] for p in parts),
                decisions_sha256=checksum.hexdigest(),
                segments=parts,
                splits={str(s): read_json(CACHE / str(s) / "split.json") for s in SEEDS},
            )
            z.writestr(
                entry("manifest.json"), json.dumps(meta, sort_keys=True, indent=2).encode() + b"\n"
            )
        if lock != digest(LOCK) or state != frozen():
            raise ValueError("Changed state during export")
        path.replace(ARCHIVE)
    (DIST / "SHA256SUMS").write_text(f"{digest(ARCHIVE)}  submission.zip\n", encoding="ascii")
    print("Packed", meta["rows"], "decisions", flush=True)


def check(workers):
    state = frozen()
    if digest(ARCHIVE) != (DIST / "SHA256SUMS").read_text().split()[0]:
        raise ValueError("Archive hash mismatch")
    with ZipFile(ARCHIVE) as z:
        meta = json.loads(z.read("manifest.json"))
        if (
            sorted(z.namelist()) != sorted([*FILES, "manifest.json", "results/decisions.json"])
            or any(meta[k] != v for k, v in state.items())
            or meta["frozen_sha256"] != digest(LOCK)
            or any(hashlib.sha256(z.read(k)).hexdigest() != v for k, v in state["source"].items())
            or meta["splits"] != {str(s): read_json(CACHE / str(s) / "split.json") for s in SEEDS}
        ):
            raise ValueError("Invalid manifest or source")
        with TemporaryDirectory(dir=DIST) as temp:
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
    print(f"Verified {meta['rows']:,} decisions.", flush=True)
