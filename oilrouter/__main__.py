"""Run data preparation, training, routing and packaging from a single CLI."""

import argparse
import os

from .config import Catalog
from .storage import SEEDS


def show_catalog(cfg, show_all):
    if show_all:
        print("\n".join(cfg.names))
        return
    print("Default", cfg.spec["default"], "| cost weights", cfg.spec["preferences"])
    for key, profile in cfg.profiles.items():
        print(
            f"{key:12} calls <= {profile.calls:2}   caution {profile.caution:g}   "
            f"agreement {profile.agreement:g}"
        )
    print("adaptive    learns the profile and price by region")
    print(len(cfg.rates) - 1, "prices per family, minimum and preferences")
    print(len(cfg.names), "settings. Use list --all for exact names.")


def show_choices(cfg, weight):
    from .manifest import frozen
    from .pareto import compromise
    from .storage import RUN, read_json

    state = frozen()
    weights = cfg.spec["preferences"] if weight is None else {"custom": weight}
    print("Seed   Preference     Frozen setting                  Train macro    Train USD")
    names = list(cfg.points)
    for seed in SEEDS:
        metrics = read_json(RUN / str(seed) / "policy.json")["validation"]
        q, c = ([metrics[n][key] for n in names] for key in ("accuracy", "usd"))
        for key, w in weights.items():
            j = compromise(q, c, w)
            if weight is None and names[j] != state["seeds"][str(seed)]["presets"][key]:
                raise ValueError("Changed training choice")
            print(f"{seed:4}   {key:14} {names[j]:30} {q[j]:8.3f}%   {c[j]:10.2f}")


def main():
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    parser = argparse.ArgumentParser(prog="python -m oilrouter")
    commands = parser.add_subparsers(dest="command", required=True)
    ls = commands.add_parser("list", help="Show the configured families or every setting")
    ls.add_argument("--all", action="store_true")
    choose = commands.add_parser("choose", help="Show per-seed training preferences")
    choose.add_argument("--weight", type=float, help="Cost weight from 0 to 1")
    commands.add_parser("prepare", help="Prepare the pinned benchmark and response cache")
    for name, help_text in (
        ("train", "Fit predictors, select policies and freeze settings"),
        ("sweep", "Reuse fitted predictors to select and freeze policies"),
        ("export", "Export the frozen catalogue and package the decisions"),
        ("check", "Reproduce and verify every archived decision"),
        ("run-all", "Prepare, train, export and check in order"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--workers", type=int, choices=range(1, len(SEEDS) + 1), default=len(SEEDS)
        )
    args = parser.parse_args()
    cfg = Catalog.load()
    if args.command == "list":
        return show_catalog(cfg, args.all)
    if args.command == "choose":
        if args.weight is not None and not 0 <= args.weight <= 1:
            parser.error("Use --weight between 0 and 1")
        return show_choices(cfg, args.weight)

    from . import benchmark, manifest, submission
    from .training import backbone, fit, selection, signals

    if args.command in ("prepare", "run-all"):
        benchmark.prepare()
    if args.command in ("train", "run-all"):
        backbone.train(args.workers)
        signals.train(args.workers)
        fit.train(args.workers)
    if args.command in ("train", "sweep", "run-all"):
        selection.train(args.workers)
        manifest.freeze()
    if args.command in ("export", "run-all"):
        submission.export(args.workers)
    if args.command in ("check", "run-all"):
        submission.check(args.workers)


if __name__ == "__main__":
    main()
