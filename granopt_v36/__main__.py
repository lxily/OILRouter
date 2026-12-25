"""Offline training, catalogue inspection and audited export."""
import argparse
import os


def main():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    from granopt.common import SEEDS, read_json
    from granopt_v27.prepare import prepare
    from granopt_v27.train import train as backbone
    from granopt_v35 import signals
    from granopt_v35.prepare import prepare as responses
    from . import fit, release, train
    from .config import Catalog
    from .policy import compromise

    stages = {
        "prepare": prepare, "responses": responses,
        "backbone": lambda: backbone(workers), "signals": lambda: signals.train(workers),
        "fit": lambda: fit.train(workers), "select": lambda: train.train(workers),
        "freeze": release.freeze, "export": lambda: release.export(workers),
        "check": lambda: release.check(workers),
    }
    parser = argparse.ArgumentParser(prog="python -m granopt_v36")
    parser.add_argument("stage", choices=[*stages, "list", "choose", "sweep", "run-all"])
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--all", action="store_true", help="Print each setting for list")
    parser.add_argument("--weight", type=float, help="Cost preference in [0, 1] for choose")
    args = parser.parse_args()
    workers = args.workers
    if args.weight is not None and (args.stage != "choose" or not 0 <= args.weight <= 1):
        parser.error("Use --weight between 0 and 1 with choose")
    cfg = Catalog.load()
    if args.stage == "list":
        if args.all:
            print("\n".join(cfg.names))
            return
        print("Default", cfg.spec["default"], "| cost weights", cfg.spec["preferences"])
        for k, v in cfg.profiles.items():
            print(f"{k:12} calls <= {v.calls:2}   caution {v.caution:g}   agreement {v.agreement:g}")
        print("adaptive    learns the profile and price by region")
        print(len(cfg.rates) - 1, "prices per family, minimum and preferences")
        print(len(cfg.names), "settings. Use list --all for exact names.")
    elif args.stage == "choose":
        state = release.frozen()
        weights = cfg.spec["preferences"] if args.weight is None else {"custom": args.weight}
        print("Seed   Preference     Frozen setting                  Train macro    Train USD")
        for seed in SEEDS:
            policy = read_json(fit.RUN / str(seed) / "policy.json")
            names = list(cfg.points)
            metrics = policy["validation"]
            q, c = ([metrics[n][key] for n in names] for key in ("accuracy", "usd"))
            for k, w in weights.items():
                j = compromise(q, c, w)
                if args.weight is None and names[j] != state["seeds"][str(seed)]["presets"][k]:
                    raise ValueError("Changed training choice")
                print(f"{seed:4}   {k:14} {names[j]:30} {q[j]:8.3f}%   {c[j]:10.2f}")
    elif args.stage in ("run-all", "sweep"):
        for stage, job in stages.items():
            if args.stage == "run-all" or stage in ("select", "freeze", "export", "check"):
                job()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
