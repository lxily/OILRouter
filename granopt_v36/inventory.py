"""Only files needed for this release. Older experiment drivers are excluded."""
from granopt.common import ROOT

TRAINING = (
    "pyproject.toml", "uv.lock", "v36.yaml",
    *(f"granopt/{n}.py" for n in ("__init__", "assets", "common", "data", "download", "features")),
    "granopt_v5/__init__.py", "granopt_v5/context.py",
    *(f"granopt_v26/{n}.py" for n in ("__init__", "learner", "prepare")),
    *(f"granopt_v27/{n}.py" for n in ("__init__", "prepare", "predict", "train", "forms", "calibrate")),
    *(f"granopt_v28/{n}.py" for n in ("__init__", "market", "difficulty")),
    "granopt_v29/__init__.py", "granopt_v29/transfer.py",
    "granopt_v30/__init__.py", "granopt_v30/replies.py",
    *(f"granopt_v35/{n}.py" for n in ("__init__", "prepare", "signals", "reply", "core", "probe",
                                     "confidence", "reserve", "agree")),
    *(f"granopt_v36/{n}.py" for n in ("__init__", "inventory", "config", "fit", "train", "policy")),
)
FILES = (*TRAINING, "README.md", "tests/test_v36.py", "granopt_v36/__main__.py",
         "granopt_v36/router.py", "granopt_v36/release.py")


def source(name):
    return ROOT / name
