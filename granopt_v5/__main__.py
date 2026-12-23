"""GranOpt multi-configuration CLI."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor


def main():
    for env in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env] = "1"
    from granopt.common import SEEDS

    from .context import cache
    from .experiment import config, validate

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step", choices=["validate", "fit", "export", "report", "package", "run-all"]
    )
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    seeds = (args.seed,) if args.seed else SEEDS
    if args.seed and args.step in ("package", "report"):
        parser.error("Full track required for package and report")
    if args.step in ("validate", "fit", "export", "run-all"):
        cache()
    if args.step in ("validate", "run-all"):
        with ProcessPoolExecutor(max_workers=min(len(seeds), config()["workers"])) as pool:
            list(pool.map(validate, seeds))
    if args.step in ("fit", "run-all"):
        from .release import fit

        with ProcessPoolExecutor(max_workers=min(len(seeds), config()["workers"])) as pool:
            list(pool.map(fit, seeds))
    if args.step in ("export", "run-all"):
        from .release import export

        export(seeds)
    if args.seed:
        return
    if args.step in ("report", "run-all"):
        from .report import report

        report()
    if args.step in ("package", "run-all"):
        from .release import package

        package()


if __name__ == "__main__":
    main()
