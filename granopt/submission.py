"""Keep joining of official keys outside the prediction boundary."""

import csv
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from threadpoolctl import threadpool_limits

from .common import (
    ARCHIVE_HASH,
    DATA,
    DIST,
    ENCODER,
    OUT,
    ROOT,
    SEEDS,
    SNAPSHOT,
    UPSTREAM,
    digest,
    read_json,
    signature,
    write_json,
)
from .features import features
from .router import Router

HEADER = ["seed", "dataset", "index", "model", "split", "config"]


def frozen_manifest(seed):
    folder = OUT / str(seed)
    meta = read_json(folder / "frozen.json")
    audit = read_json(OUT / "audit.json")["seeds"][str(seed)]
    if (
        meta["seed"] != seed
        or meta["policy"] != digest(folder / "policy.npz")
        or meta["source"] != signature()
        or meta["features"] != digest(DATA / "features.json")
        or meta["selection"] != digest(folder / "selection.json")
        or meta["split_hash"] != audit["split_hash"]
        or meta["inference_files"]
        != {name: digest(DATA / str(seed) / name) for name in ("queries.npz", "join.json")}
    ):
        raise ValueError("Frozen run has changed, revalidate and freeze before export")
    return meta


def inputs(seed):
    with np.load(DATA / str(seed) / "queries.npz") as q:
        if set(q.files) != {"available", "rows"}:
            raise ValueError("Unexpected query fields")
        return q["rows"], q["available"]


def validate_rows(rows, seed, keys, available, models):
    if len(rows) != len(keys) or len(rows) != len(available):
        raise ValueError("Incomplete query coverage")
    seen = set()
    for record, (ds, split, idx), mask in zip(rows, keys, available):
        model = record[3]
        if record != [str(seed), ds, str(idx), model, split, "auto"]:
            raise ValueError("Official identifiers changed or misaligned")
        if model not in models or not mask[models.index(model)]:
            raise ValueError("Unavailable model")
        # Duplicate source IDs with distinct prompts have disjoint candidate sets.
        key = (ds, split, idx, model)
        if key in seen:
            raise ValueError("Duplicate or ambiguous decision")
        seen.add(key)


def export(seeds):
    x = features()
    models = read_json(DATA / "models.json")
    with threadpool_limits(limits=1):
        for seed in seeds:
            folder = OUT / str(seed)
            frozen_manifest(seed)
            router = Router.load(folder / "policy.npz")
            if router.models != models:
                raise ValueError("Model order changed")
            indices, available = inputs(seed)
            choices = router.route_features(x[indices], available)
            keys = read_json(DATA / str(seed) / "join.json")
            rows = [
                [str(seed), d, str(i), models[m], split, "auto"]
                for (d, split, i), m in zip(keys, choices, strict=True)
            ]
            validate_rows(rows, seed, keys, available, models)
            path = folder / "decisions.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(HEADER)
                writer.writerows(rows)
            write_json(
                folder / "export.json",
                {
                    "frozen": digest(folder / "frozen.json"),
                    "decisions": digest(path),
                    "count": len(rows),
                },
            )
            print(f"{seed}: validated {len(rows)} decisions")


def validated_decisions(seed):
    folder = OUT / str(seed)
    frozen = frozen_manifest(seed)
    meta = read_json(folder / "export.json")
    path = folder / "decisions.csv"
    if (
        meta["frozen"] != digest(folder / "frozen.json")
        or meta["decisions"] != digest(path)
        or meta["count"] != 3738
    ):
        raise ValueError("Invalid export provenance")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("Invalid export header")
        rows = list(reader)
    if len(rows) != meta["count"]:
        raise ValueError("Wrong decision count")
    _, mask = inputs(seed)
    validate_rows(
        rows, seed, read_json(DATA / str(seed) / "join.json"), mask, read_json(DATA / "models.json")
    )
    return frozen, rows


def package():
    decisions, configs = [], {}
    for seed in SEEDS:
        frozen, rows = validated_decisions(seed)
        configs[seed] = frozen
        decisions.extend(rows)
    DIST.mkdir(exist_ok=True)
    target = DIST / "decisions.csv"
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(decisions)
    manifest = {
        "track": "Performance-Cost",
        "train_ratio": 0.7,
        "upstream": UPSTREAM,
        "data": SNAPSHOT,
        "archive_sha256": ARCHIVE_HASH,
        "encoder": ENCODER,
        "seeds": configs,
        "config": "auto",
        "decisions_sha256": digest(target),
    }
    archive = DIST / "submission.zip"
    # Explicit allowlist. Never walk caches, labels or checkpoints into the public archive.
    files = ["README.md", "config.yaml", "pyproject.toml", "uv.lock"]
    files += [
        "granopt/" + name
        for name in (
            "__init__.py",
            "__main__.py",
            "assets.py",
            "common.py",
            "data.py",
            "download.py",
            "experiments.py",
            "features.py",
            "optimization.py",
            "predictors.py",
            "report.py",
            "router.py",
            "submission.py",
        )
    ]
    with ZipFile(archive, "w") as zf:
        for name in sorted(files):
            zf.writestr(ZipInfo(name), (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
        zf.writestr(
            ZipInfo("results/decisions.csv"), target.read_bytes(), compress_type=ZIP_DEFLATED
        )
        zf.writestr(
            ZipInfo("manifest.json"),
            json.dumps(manifest, indent=2, sort_keys=True),
            compress_type=ZIP_DEFLATED,
        )
    with ZipFile(archive) as zf:
        if zf.testzip() or set(zf.namelist()) != set(
            files + ["results/decisions.csv", "manifest.json"]
        ):
            raise ValueError("Submission ZIP validation failed")
    checksum = digest(archive)
    (DIST / "SHA256SUMS").write_text(f"{checksum}  submission.zip\n", encoding="utf-8")
    (DIST / "issue.md").write_text(
        f"""# [Leaderboard] GranOpt-Router · Performance–Cost

## Evaluation track
Performance–Cost

## Results package URL
<insert a versioned public download URL>

SHA-256 `{checksum}`

## Router and adaptor
See `granopt/router.py`, `granopt/data.py` and the reproduction instructions in the ZIP.

## Method
We select a policy by minimizing cost under a macro quality constraint on each training split.
Clusters may use a fixed model or a cross-fitted ridge predictor, with MILP and neighborhood
search evaluated by training-only validation. We use frozen MiniLM-L6-v2 instead of GTE.
The five seeds use the same selection rule and all 13 eligible-pool models. See README for
the two original-index collisions and the quarantine of conflicting training rows.

Paper link (if available) — <insert arXiv URL or omit>
""",
        encoding="utf-8",
    )
    print(f"Packaged {len(decisions)} decisions in {archive} ({checksum})")
