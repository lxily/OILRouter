"""Command-line entry point for GranOpt-Router."""

import argparse
import os
import sys


def main():
    if not sys.flags.utf8_mode:
        # The pinned loader opens some UTF-8 data without an explicit encoding on Windows.
        import subprocess

        raise SystemExit(
            subprocess.call([sys.executable, "-X", "utf8", "-m", "granopt", *sys.argv[1:]])
        )
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from .common import SEEDS

    parser = argparse.ArgumentParser(description="GranOpt-Router · Performance–Cost")
    steps = ["prepare", "encode", "validate", "select", "fit", "export", "report", "package"]
    parser.add_argument("command", choices=steps + ["run-all"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--method", choices=["A", "B", "both"], default="both")
    args = parser.parse_args()
    if args.method != "both" and args.command != "validate":
        parser.error("--method is only supported by validate")
    if args.seed is not None and args.command == "package":
        parser.error("package requires all five official seeds")
    seeds = SEEDS if args.seed is None else (args.seed,)
    for step in steps if args.command == "run-all" else [args.command]:
        print(f"GranOpt | {step}", flush=True)
        if step == "prepare":
            from .data import prepare

            prepare()
        elif step == "encode":
            from .features import encode

            encode()
        elif step == "validate":
            from .experiments import validate

            for method in ("A", "B") if args.method == "both" else (args.method,):
                validate(seeds, method)
        elif step == "select":
            from .experiments import select

            select(seeds)
        elif step == "fit":
            from .router import fit

            fit(seeds)
        elif step == "export":
            from .submission import export

            export(seeds)
        elif step == "report":
            from .report import report

            report(seeds)
        elif step == "package" and args.seed is None:
            from .submission import package

            package()


if __name__ == "__main__":
    main()
