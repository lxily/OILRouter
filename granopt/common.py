"""Project paths and immutable experiment metadata."""

import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
DATA = LOCAL / "prepared"
OUT = ROOT / "artifacts"
DIST = ROOT / "dist"
UPSTREAM = "811df08b1b37646064eeb8cb6acfd498bf99885a"
SNAPSHOT = "374c617392605287a451c308a6042e758a651f41"
ARCHIVE_HASH = "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1"
ENCODER = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEEDS = (42, 999, 2024, 2025, 3407)
TRACK = "config/baseline_config_performance_cost.yaml"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def signature():
    sources = [ROOT / "config.yaml", ROOT / "uv.lock", *sorted((ROOT / "granopt").glob("*.py"))]
    return {p.name: digest(p) for p in sources}
