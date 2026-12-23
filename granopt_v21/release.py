"""Freeze all targets before any test decisions, then validate one combined export."""

import csv
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from threadpoolctl import threadpool_limits

from granopt.common import (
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
    settings,
    write_json,
)
from granopt.features import encode_prompts, features
from granopt.submission import HEADER, inputs
from granopt_v5.context import design, load_inputs, text_features
from granopt_v5.release import Router as ClusterRouter
from granopt_v5.release import check_frozen as check_v5
from granopt_v5.release import save_csv, verify
from granopt_v6.bank import recipes
from granopt_v17.prepare import predict
from granopt_v17.study import route
from granopt_v19.pricing import offers
from granopt_v20.market import tables
from granopt_v20.release import Router as CoreRouter
from granopt_v20.release import check_frozen as check_v20

from .curve import DEFAULT, EXCHANGES, LEGACY, NAMES, SETTINGS, SPECS, shared

RUN = OUT / "v21"
DEST = DIST / "v21"
ROUTER_NAME = "OILRouter"
OIL = "Office Intelligence Lab"
RELEASE_TAG = "v21.0"
RELEASE_URL = (
    f"https://github.com/lxily/{ROUTER_NAME}/releases/download/{RELEASE_TAG}/submission.zip"
)
DOC = ROOT / "README_V21.md"
if not DOC.exists():
    DOC = ROOT / "README.md"

# Explicit allowlist for the reproducible source archive.
SOURCES = (
    "config.yaml",
    "granopt/__init__.py",
    "granopt/__main__.py",
    "granopt/assets.py",
    "granopt/common.py",
    "granopt/data.py",
    "granopt/download.py",
    "granopt/experiments.py",
    "granopt/features.py",
    "granopt/optimization.py",
    "granopt/predictors.py",
    "granopt/report.py",
    "granopt/router.py",
    "granopt/submission.py",
    "granopt_v16/__init__.py",
    "granopt_v16/banks.py",
    "granopt_v16/models.py",
    "granopt_v16/prepare.py",
    "granopt_v16/selector.py",
    "granopt_v17/__init__.py",
    "granopt_v17/banks.py",
    "granopt_v17/exchange.py",
    "granopt_v17/offers.py",
    "granopt_v17/prepare.py",
    "granopt_v17/search.py",
    "granopt_v17/study.py",
    "granopt_v19/__init__.py",
    "granopt_v19/ledger.py",
    "granopt_v19/pricing.py",
    "granopt_v19/search.py",
    "granopt_v19/study.py",
    "granopt_v20/__init__.py",
    "granopt_v20/__main__.py",
    "granopt_v20/elite.py",
    "granopt_v20/graph.py",
    "granopt_v20/market.py",
    "granopt_v20/release.py",
    "granopt_v20/report.py",
    "granopt_v20/study.py",
    "granopt_v21/__init__.py",
    "granopt_v21/__main__.py",
    "granopt_v21/curve.py",
    "granopt_v21/release.py",
    "granopt_v21/validation.py",
    "granopt_v5/__init__.py",
    "granopt_v5/__main__.py",
    "granopt_v5/context.py",
    "granopt_v5/experiment.py",
    "granopt_v5/nested.py",
    "granopt_v5/pareto.py",
    "granopt_v5/release.py",
    "granopt_v5/report.py",
    "granopt_v5/search.py",
    "granopt_v6/__init__.py",
    "granopt_v6/bank.py",
    "granopt_v6/evolution.py",
    "granopt_v7/__init__.py",
    "granopt_v7/hybrid.py",
    "granopt_v7/prepare.py",
    "granopt_v7/semantics.py",
    "granopt_v8/__init__.py",
    "granopt_v8/engine.py",
    "granopt_v8/facility.py",
    "granopt_v8/prepare.py",
    "pyproject.toml",
    "uv.lock",
    "v16.yaml",
    "v17.yaml",
    "v19.yaml",
    "v20.yaml",
    "v21.json",
    "v5.yaml",
    "v6.yaml",
    "v7.yaml",
    "v8.yaml",
)


def metadata():
    if read_json(SETTINGS) != SPECS:
        raise ValueError("Configuration changed during the run")
    hashes = {p: digest(ROOT / p) for p in SOURCES}
    hashes["README.md"] = digest(DOC)
    records = {}
    for seed in SEEDS:
        parents = {}
        for tag, check in [("v5", check_v5), ("v20", check_v20)]:
            upstream = check(seed)
            fp = upstream["hashes"]
            # granopt.common.signature stores the base package's modules by basename.
            expected = {
                (f"granopt/{path}" if "/" not in path and path.endswith(".py") else path): sha
                for path, sha in fp["source"].items()
            }
            if any(hashes.get(path) != sha for path, sha in expected.items()):
                raise ValueError("Incomplete or modified parent code")
            if tag == "v20" and not set(EXCHANGES).issubset(upstream["selection"]):
                raise ValueError("Unknown exchange")
            if tag == "v5" and LEGACY not in upstream["selection"]:
                raise ValueError("Missing cluster policy")
            parents[tag] = digest(OUT / tag / str(seed) / "frozen.json")
        records[str(seed)] = {
            "parents": parents,
            "split": read_json(OUT / "audit.json")["seeds"][str(seed)]["split_hash"],
        }
    return {
        "track": "Performance-Cost",
        "router": ROUTER_NAME,
        "acronym": {"OIL": OIL},
        "version": f"{ROUTER_NAME} {RELEASE_TAG}",
        "train_ratio": 0.7,
        "upstream": UPSTREAM,
        "archive_sha256": ARCHIVE_HASH,
        "data": SNAPSHOT,
        "encoder": ENCODER,
        "configurations": list(NAMES),
        "settings": SPECS,
        "seeds": records,
        "source": hashes,
        "models": read_json(DATA / "models.json"),
    }


def freeze():
    write_json(RUN / "frozen.json", metadata())
    print(f"Frozen {len(NAMES)} settings across {len(SEEDS)} seeds", flush=True)


def check_frozen():
    record = read_json(RUN / "frozen.json")
    if metadata() != record:
        raise ValueError("Code, settings or trained inputs changed after freeze")
    return record


class Router:
    def __init__(self, seed):
        check_frozen()
        self.core = CoreRouter(seed)
        self.legacy = ClusterRouter(seed)
        self.models = self.core.models
        if self.legacy.models != self.models:
            raise ValueError("Incompatible model order")
        self.selection = NAMES

    def batch(self, x, mat, z, available):
        if available.shape != (len(x), len(self.models)) or not available.any(axis=1).all():
            raise ValueError("Invalid available models")
        core = self.core
        groups, features_by_family, _ = core.engine.infer(x, mat, z)
        parts = features_by_family["metric"]
        ref = self.models.index("gpt-5")
        controls, old, revised = predict(
            core.learner, x, z, parts, groups, core.parent, available, ref, recipes()
        )
        out = shared(parts, groups, core.parent, available, ref, old)
        raw = offers(parts, groups, core.parent, controls, old, revised, available)
        menu = tables(raw, core.calibration, core.anchor, core.cfg, len(self.models))
        for name in EXCHANGES:
            out[name] = route(menu, controls, core.rules[name])
        key = self.legacy.selection[LEGACY]
        out[LEGACY] = next(v for k, v in self.legacy.engine.route(x, mat, z, available) if k == key)
        for name in NAMES:
            ids = out[name]
            if (
                ids.shape != (len(x),)
                or (ids < 0).any()
                or not available[np.arange(len(x)), ids].all()
            ):
                raise ValueError("Ineligible output")
        return {name: out[name] for name in NAMES}

    def route(self, prompt, candidates, setting=DEFAULT):
        allowed = np.isin(self.models, list(candidates))[None, :]
        if not allowed.any():
            raise ValueError("No eligible model")
        with threadpool_limits(limits=1):
            x = encode_prompts([prompt], settings())
            mat, z = design(x, *text_features([prompt]))
            return self.models[self.batch(x, mat, z, allowed)[setting][0]]


def export():
    check_frozen()
    with threadpool_limits(limits=1):
        x = features()
        for seed in SEEDS:
            folder = RUN / str(seed)
            router = Router(seed)
            idx, available = inputs(seed)
            mat, z = load_inputs(x[idx], idx)
            pred = router.batch(x[idx], mat, z, available)
            # Only here does the runner join benchmark IDs, outside the prediction API.
            keys = read_json(DATA / str(seed) / "join.json")
            if len(keys) != 3738:
                raise ValueError("Unexpected official test split size")
            rows = []
            for name in router.selection:
                rows.extend(
                    [
                        [str(seed), d, str(i), router.models[m], split, name]
                        for (d, split, i), m in zip(keys, pred[name], strict=True)
                    ]
                )
            verify(rows, seed, router.selection, keys, available, router.models)
            path = folder / "decisions.csv"
            folder.mkdir(parents=True, exist_ok=True)
            save_csv(path, rows)
            write_json(
                folder / "export.json",
                {"frozen": digest(RUN / "frozen.json"), "csv": digest(path)},
            )
            print(f"{seed} · {len(rows)} verified decisions", flush=True)


def combined_rows():
    all_rows = []
    for seed in SEEDS:
        folder = RUN / str(seed)
        path = folder / "decisions.csv"
        if read_json(folder / "export.json") != {
            "frozen": digest(RUN / "frozen.json"),
            "csv": digest(path),
        }:
            raise ValueError("Stale or edited decisions")
        with path.open(encoding="utf8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != HEADER:
                raise ValueError("CSV header mismatch")
            rows = list(reader)
        verify(
            rows,
            seed,
            NAMES,
            read_json(DATA / str(seed) / "join.json"),
            inputs(seed)[1],
            read_json(DATA / "models.json"),
        )
        all_rows.extend(rows)
    return all_rows


def inspect():
    from hashlib import sha256

    record = check_frozen()
    file = DEST / "submission.zip"
    with ZipFile(file) as z:
        expected = set(record["source"]) | {"manifest.json", "results/decisions.csv"}
        if z.testzip() or set(z.namelist()) != expected or len(z.namelist()) != len(expected):
            raise ValueError("Unexpected archive files")
        for name, checksum in record["source"].items():
            if sha256(z.read(name)).hexdigest() != checksum:
                raise ValueError("Source mismatch")
        csv_path = DEST / "decisions.csv"
        if z.read("results/decisions.csv") != csv_path.read_bytes():
            raise ValueError("Decisions differ")
        count = len(NAMES) * len(SEEDS) * 3738
        if json.loads(z.read("manifest.json")) != {
            **record,
            "rows": count,
            "decisions_sha256": digest(csv_path),
        }:
            raise ValueError("Manifest mismatch")
    with csv_path.open(encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != HEADER or list(reader) != combined_rows():
            raise ValueError("Decision coverage mismatch")
    if (DEST / "SHA256SUMS").read_text(encoding="utf8").split()[0] != digest(file):
        raise ValueError("Archive checksum differs")
    print(f"{len(NAMES)} settings, {count} verified rows, SHA-256 {digest(file)}")


def package():
    manifest = check_frozen()
    DEST.mkdir(parents=True, exist_ok=True)
    rows = combined_rows()
    csvpath = DEST / "decisions.csv"
    save_csv(csvpath, rows)
    manifest = {**manifest, "rows": len(rows), "decisions_sha256": digest(csvpath)}
    file = DEST / "submission.zip"
    with ZipFile(file, "w", compression=ZIP_DEFLATED) as z:
        for name in sorted(manifest["source"]):
            path = DOC if name == "README.md" else ROOT / name
            z.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
        z.writestr(
            ZipInfo("manifest.json"),
            json.dumps(manifest, indent=2, sort_keys=True),
            compress_type=ZIP_DEFLATED,
        )
        z.writestr(
            ZipInfo("results/decisions.csv"), csvpath.read_bytes(), compress_type=ZIP_DEFLATED
        )
    sha = digest(file)
    (DEST / "SHA256SUMS").write_text(f"{sha}  submission.zip\n", encoding="utf8")
    inspect()
    (DEST / "issue.md").write_text(
        f"""# [Leaderboard] {ROUTER_NAME} · Performance–Cost

## Evaluation track
Performance–Cost

## Results package URL
{RELEASE_URL}

## Router and adaptor
The ZIP includes the complete code. See README.md, granopt/data.py, granopt_v21/curve.py, granopt_v21/release.py and v21.json.

## Method description
Please list this router as **{ROUTER_NAME}**. OIL stands for **{OIL}**. The release tag is {RELEASE_TAG}.

A frozen MiniLM-L6-v2 encoder, lexical features and a learned semantic partition feed conditional score and cost predictions. We combine model factors and paired substitution estimates. The sweep includes a normalized cost multiplier, regional policies, budget exchanges and a clustering policy. Each configuration makes one choice from the eligible models. There are {len(NAMES)} settings for all five official 70/30 splits. Each seed uses its own training data. Several settings were previously run on the public snapshot and their aggregate performance was known. The new price sweep was fixed before export. See README.md for validation history and configuration IDs.

Coverage note. Two distinct ArenaHard prompts in seed 999 share index 103 and split. Both are retained with disjoint eligible model sets. Please join using model as well as seed, split, dataset and original index. Training source-key collisions were quarantined.

ZIP SHA-256 `{sha}`
""",
        encoding="utf8",
    )
