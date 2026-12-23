"""Release commands. Only the explicit freeze stage may refresh settings."""

import argparse
import os


def main():
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    from .release import export, freeze, inspect, package

    commands = {"freeze": freeze, "export": export, "package": package, "check": inspect}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*commands, "run-all"))
    stage = parser.parse_args().stage
    if stage == "run-all":
        freeze()
        export()
        package()
    else:
        commands[stage]()


if __name__ == "__main__":
    main()
