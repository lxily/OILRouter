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
    signature,
    write_json,
)
from granopt.features import encode_prompts, features
from granopt.submission import HEADER, inputs

from .context import Gate, design, load_inputs, text_features
from .experiment import RUN, Engine, config, fit_family, train_inputs, validated
from .pareto import select

DEST = DIST / "v5"


def source_hashes():
    return {
        **signature(),
        "v5.yaml": digest(ROOT / "v5.yaml"),
        **{
            "granopt_v5/" + p.name: digest(p)
            for p in sorted((ROOT / "granopt_v5").glob("*.py"))
            if p.name
            in (
                "__init__.py",
                "__main__.py",
                "context.py",
                "experiment.py",
                "search.py",
                "pareto.py",
                "release.py",
            )
        },
    }


def fingerprints(seed):
    folder = RUN / str(seed)
    return {
        "source": source_hashes(),
        "split": read_json(OUT / "audit.json")["seeds"][str(seed)]["split_hash"],
        "features": digest(DATA / "features.json"),
        "models": digest(DATA / "models.json"),
        "inference": {n: digest(DATA / str(seed) / n) for n in ("queries.npz", "join.json")},
        "files": {n: digest(folder / n) for n in ("validation.json", "policy.json", "weights.npz")},
    }


def fit(seed):
    with threadpool_limits(limits=1):
        folder = RUN / str(seed)
        cfg = config()
        results = validated(seed)
        selection = select(results["validation"], cfg)
        data, mat, z = train_inputs(seed)
        engine, _ = fit_family(data, mat, z, cfg, seed)
        np.savez(
            folder / "weights.npz",
            coef=engine.gate.coef,
            intercept=engine.gate.intercept,
            centers=engine.centers,
        )
        write_json(
            folder / "policy.json",
            {
                "models": read_json(DATA / "models.json"),
                "selection": selection,
                "rules": {tag: engine.policies[tag] for tag in selection.values()},
            },
        )
        write_json(
            folder / "frozen.json",
            {"seed": seed, "selection": selection, "hashes": fingerprints(seed)},
        )
        print(
            f"Frozen {seed} · {len(selection)} settings · balanced {selection['balanced']}",
            flush=True,
        )


def check_frozen(seed):
    folder = RUN / str(seed)
    meta = read_json(folder / "frozen.json")
    if meta["seed"] != seed or meta["hashes"] != fingerprints(seed):
        raise ValueError("Modified frozen inputs or code")
    return meta


class Router:
    def __init__(self, seed):
        meta = check_frozen(seed)
        folder = RUN / str(seed)
        pack = read_json(folder / "policy.json")
        self.models = pack["models"]
        self.selection = meta["selection"]
        if self.selection != pack["selection"] or self.models != read_json(DATA / "models.json"):
            raise ValueError("Policy metadata mismatch")
        with np.load(folder / "weights.npz") as w:
            self.engine = Engine(
                Gate(w["coef"], w["intercept"]),
                w["centers"],
                pack["rules"],
                self.models.index("gpt-5"),
            )

    def route(self, prompt, candidates, setting="balanced"):
        allowed = np.isin(self.models, list(candidates))[None, :]
        if not allowed.any():
            raise ValueError("No eligible model")
        with threadpool_limits(limits=1):
            x = encode_prompts([prompt], settings())
            mat, z = design(x, *text_features([prompt]))
            decisions = dict(self.engine.route(x, mat, z, allowed))
            return self.models[decisions[self.selection[setting]][0]]


def verify(rows, seed, names, keys, available, models):
    n = len(keys)
    if n != len(available) or len(rows) != n * len(names) or not names:
        raise ValueError("Unexpected coverage")
    for k, name in enumerate(names):
        seen = set()
        for row, (d, split, i), mask in zip(
            rows[k * n : (k + 1) * n], keys, available, strict=True
        ):
            chosen = row[3]
            if row != [str(seed), d, str(i), chosen, split, name]:
                raise ValueError("Misaligned decisions or setting")
            if chosen not in models or not mask[models.index(chosen)]:
                raise ValueError("Ineligible decision")
            identity = d, split, i, chosen
            if identity in seen:
                raise ValueError("Ambiguous decision")
            seen.add(identity)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)


def export(seeds):
    for seed in seeds:
        check_frozen(seed)
    with threadpool_limits(limits=1):
        x = features()
        for seed in seeds:
            folder = RUN / str(seed)
            router = Router(seed)
            idx, available = inputs(seed)
            mat, z = load_inputs(x[idx], idx)
            pred = dict(router.engine.route(x[idx], mat, z, available))
            # Only here does the runner join benchmark IDs, outside the prediction API.
            keys = read_json(DATA / str(seed) / "join.json")
            if len(keys) != 3738:
                raise ValueError("Unexpected official test split size")
            rows = []
            for name, tag in router.selection.items():
                rows.extend(
                    [
                        [str(seed), d, str(i), router.models[m], split, name]
                        for (d, split, i), m in zip(keys, pred[tag], strict=True)
                    ]
                )
            verify(rows, seed, router.selection, keys, available, router.models)
            path = folder / "decisions.csv"
            save_csv(path, rows)
            write_json(
                folder / "export.json",
                {"frozen": digest(folder / "frozen.json"), "csv": digest(path)},
            )
            print(f"{seed} · {len(rows)} verified decisions", flush=True)


def package():
    DEST.mkdir(parents=True, exist_ok=True)
    choices = {}
    all_rows = []
    names = None
    for seed in SEEDS:
        meta = check_frozen(seed)
        folder = RUN / str(seed)
        path = folder / "decisions.csv"
        if read_json(folder / "export.json") != {
            "frozen": digest(folder / "frozen.json"),
            "csv": digest(path),
        }:
            raise ValueError("Stale or edited decisions")
        if names is None:
            names = list(meta["selection"])
        if names != list(meta["selection"]):
            raise ValueError("Setting mismatch across seeds")
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != HEADER:
                raise ValueError("CSV header mismatch")
            rows = list(reader)
        verify(
            rows,
            seed,
            names,
            read_json(DATA / str(seed) / "join.json"),
            inputs(seed)[1],
            read_json(DATA / "models.json"),
        )
        choices[seed] = meta
        all_rows.extend(rows)
    csvpath = DEST / "decisions.csv"
    save_csv(csvpath, all_rows)
    manifest = {
        "track": "Performance-Cost",
        "version": "GranOpt-Router V5",
        "data": SNAPSHOT,
        "archive_sha256": ARCHIVE_HASH,
        "upstream": UPSTREAM,
        "encoder": ENCODER,
        "seeds": choices,
        "train_ratio": 0.7,
        "decisions_sha256": digest(csvpath),
        "configurations": names,
        "rows": len(all_rows),
    }
    files = ["pyproject.toml", "uv.lock", "config.yaml", "v5.yaml"]
    files += [
        f"granopt/{name}.py"
        for name in (
            "__init__",
            "__main__",
            "assets",
            "common",
            "data",
            "download",
            "experiments",
            "features",
            "optimization",
            "predictors",
            "report",
            "router",
            "submission",
        )
    ]
    files += [
        f"granopt_v5/{name}.py"
        for name in (
            "__init__",
            "__main__",
            "context",
            "experiment",
            "search",
            "pareto",
            "nested",
            "report",
            "release",
        )
    ]
    zipfile = DEST / "submission.zip"
    docs = ROOT / "README_V5.md"
    with ZipFile(zipfile, "w", compression=ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.writestr(ZipInfo(name), (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
        z.writestr(
            ZipInfo("README.md"),
            (docs if docs.exists() else ROOT / "README.md").read_bytes(),
            compress_type=ZIP_DEFLATED,
        )
        z.writestr(
            ZipInfo("manifest.json"),
            json.dumps(manifest, indent=2, sort_keys=True),
            compress_type=ZIP_DEFLATED,
        )
        z.writestr(
            ZipInfo("results/decisions.csv"), csvpath.read_bytes(), compress_type=ZIP_DEFLATED
        )
    with ZipFile(zipfile) as z:
        if z.testzip() or set(z.namelist()) != set(
            files + ["README.md", "manifest.json", "results/decisions.csv"]
        ):
            raise ValueError("Submission ZIP validation failed")
    sha = digest(zipfile)
    (DEST / "SHA256SUMS").write_text(sha + "  submission.zip\n", encoding="utf8")
    (DEST / "issue.md").write_text(
        f"""# [Leaderboard] GranOpt-Router V5 · Performance–Cost

## Evaluation track
Performance–Cost

## Results package URL
<add a public versioned direct download URL>

SHA-256 `{sha}`

## Router and adaptor
See README.md, granopt_v5/release.py and granopt/data.py in the ZIP.

## Method
This single-choice router learns a prompt partition and optimizes conditional model choices with
uncertainty penalties, split/merge search and Pareto dynamic programming. The {len(names)} training-selected
configurations share five official seeds. We use frozen MiniLM, hashed text features and a linear
classifier supervised by training dataset labels. The README documents the source-key collisions
and prior local evaluation of the earlier V1 router.

Paper link (if available) — <add a link or omit>
""",
        encoding="utf8",
    )
    print(f"{len(all_rows)} rows · {len(names)} settings · {zipfile} · {sha}")
