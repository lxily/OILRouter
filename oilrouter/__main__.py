"""Run data preparation, training, routing and packaging from a single CLI."""

import argparse
import os

from .config import Catalog
from .storage import SEEDS


def show_catalog(cfg, show_all):
    if show_all:
        print("\n".join(cfg.names))
        return
    print("Default", cfg.spec["default"], "| settings", len(cfg.names))
    if cfg.learned_names:
        print("auto and robust use seed-local rules and prices", cfg.spec["learned"])
    if not cfg.profiles:
        return
    print("Comparison weights", cfg.spec["preferences"])
    print("Training parity margins in paired standard errors", cfg.spec.get("parity", {}))
    for key, profile in cfg.profiles.items():
        print(
            f"{key:12} calls <= {profile.calls:2}   caution {profile.caution:g}   "
            f"agreement {profile.agreement:g}"
        )
    print("adaptive    learns the profile and price by region")
    for key, p in cfg.search.items():
        print(
            f"{key:12} calls <= {p.calls:2}   calibration {p.calibration:g}   "
            f"feedback {p.feedback:g}   guard {p.guard}   rerank {p.rerank}   "
            f"match {p.match:g}   rescue {p.rescue:g}   reprice {p.reprice:g}   "
            f"confidence {p.confidence:g}   hold {p.hold:g}   relative {p.relative:g}   "
            f"{len(p.grid(cfg.rates))} prices"
        )
    print(len(cfg.rates) - 1, "prices per static or adaptive family, minimum and preferences")
    print(len(cfg.names), "settings. Use list --all for exact names.")


def show_choices(cfg, weight, uncertainty):
    from .manifest import frozen
    from .pareto import compromise, least_cost
    from .storage import RUN, read_json

    state = frozen()
    if cfg.learned_names and weight is None and uncertainty is None:
        print("Seed   Rule         Price       Train macro    Train USD    Gap (pp)   Margin (pp)")
        for seed in SEEDS:
            fitted = state["seeds"][str(seed)]["learned"]
            for key in ("auto", "robust"):
                x = fitted["selected"][key]
                risk = x["risk"] if key == "auto" else max(x["risk"], x["spread"])
                print(
                    f"{seed:4}   {key:8}   {fitted['rates'][key]:10.7f}  {x['accuracy']:10.3f}%  {x['usd']:10.2f}   {x['gap']:9.3f}   {risk:10.3f}"
                )
    if not cfg.profiles:
        return
    print(
        "Seed   Preference     Frozen setting                  Train macro    Train USD    Gap (pp)    SE (pp)"
    )
    names = list(cfg.points)
    if uncertainty is not None and not cfg.spec.get("parity"):
        raise ValueError("Enable parity in the training configuration first")
    for seed in SEEDS:
        metrics = read_json(RUN / str(seed) / "policy.json")["validation"]
        choices = state["seeds"][str(seed)]["presets"]
        if weight is not None:
            q, c = ([metrics[n][key] for n in names] for key in ("accuracy", "usd"))
            choices = {"custom": names[compromise(q, c, weight)]}
        elif uncertainty is not None:
            g, e, c = ([metrics[n][key] for n in names] for key in ("gap", "se", "usd"))
            choices = {"custom": names[least_cost(g, e, c, uncertainty)]}
        for key, name in choices.items():
            x = metrics[name]
            paired = f"   {x['gap']:9.3f}   {x['se']:8.3f}" if "gap" in x else ""
            print(f"{seed:4}   {key:14} {name:30} {x['accuracy']:8.3f}%   {x['usd']:10.2f}{paired}")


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
    goal = choose.add_mutually_exclusive_group()
    goal.add_argument("--weight", type=float, help="Cost weight from 0 to 1")
    goal.add_argument("--uncertainty", type=float, help="Minimum paired margin in standard errors")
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
        if not cfg.profiles and (args.weight is not None or args.uncertainty is not None):
            parser.error("Enable the comparison catalogue to inspect custom weights")
        if args.weight is not None and not 0 <= args.weight <= 1:
            parser.error("Use --weight between 0 and 1")
        if args.uncertainty is not None and not 0 <= args.uncertainty <= 5:
            parser.error("Use --uncertainty between 0 and 5")
        return show_choices(cfg, args.weight, args.uncertainty)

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
