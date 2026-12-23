"""V20 experiment driver."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor


def main():
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    from granopt.common import SEEDS
    from granopt_v5.context import cache
    from granopt_v8.prepare import outer
    from granopt_v16.prepare import base
    from granopt_v17.prepare import prepare

    from .study import config

    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=(
            "outer",
            "prepare",
            "base",
            "evidence",
            "banks",
            "study",
            "report",
            "freeze",
            "export",
            "package",
            "run-all",
        ),
    )
    stage = p.parse_args().stage
    if stage in ("outer", "prepare", "base", "banks", "study", "freeze", "export", "run-all"):
        cache()
    if stage in ("outer", "prepare", "run-all"):
        with ProcessPoolExecutor(max_workers=config()["workers"]) as pool:
            list(pool.map(outer, SEEDS))
    if stage in ("prepare", "base", "run-all"):
        with ProcessPoolExecutor(max_workers=config()["workers"]) as pool:
            list(pool.map(base, SEEDS))
    if stage in ("evidence", "prepare", "run-all"):
        with ProcessPoolExecutor(max_workers=config()["workers"]) as pool:
            list(pool.map(prepare, SEEDS))
    if stage in ("banks", "prepare", "run-all"):
        from granopt_v17.banks import banks

        with ProcessPoolExecutor(max_workers=config()["workers"]) as pool:
            list(pool.map(banks, SEEDS))
    if stage in ("study", "run-all"):
        from .study import study

        with ProcessPoolExecutor(max_workers=config()["workers"]) as pool:
            list(pool.map(study, SEEDS))
    if stage in ("report", "run-all"):
        from .report import report

        report()
    if stage in ("freeze", "run-all"):
        from .release import freeze

        with ProcessPoolExecutor(max_workers=config()["workers"]) as pool:
            list(pool.map(freeze, SEEDS))
    if stage in ("export", "run-all"):
        from .release import export

        export()
    if stage in ("package", "run-all"):
        from .release import package

        package()


if __name__ == "__main__":
    main()
