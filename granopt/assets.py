"""Fetch only pinned public assets. Extract regular files under the cache root."""

import shutil
import tarfile
from pathlib import Path, PurePosixPath

import yaml

from .common import ARCHIVE_HASH, ENCODER, LOCAL, SNAPSHOT, TRACK, UPSTREAM
from .download import fetch

SOURCE_HASH = "5c70f2baf66a7d747e8c990c0b292f65b316c0a9f6aa2c02aef273e731fb732e"
MINILM = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def encoder_assets():
    for name, expected in MINILM.items():
        url = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{ENCODER}/{name}"
        fetch(
            url, LOCAL / "minilm" / name, expected, 90868376 if name.endswith("safetensors") else 0
        )


def extract(archive: Path, dest: Path, folders, tag):
    marker = dest / ".snapshot"
    if marker.exists() and marker.read_text() == tag:
        return
    print(f"Extracting {archive.name}", flush=True)
    count = 0
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            if not entry.isfile():
                continue
            parts = PurePosixPath(entry.name).parts
            if parts[:2] == ("results", "bench"):
                parts = parts[2:]
            elif parts and parts[0] in ("bench", "bench-release", f"LLMRouterBench-{UPSTREAM}"):
                parts = parts[1:]
            if not parts or parts[0] not in folders:
                continue
            target = dest.joinpath(*parts)
            if not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError("Invalid archive path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(entry) as raw, target.open("wb") as out:
                shutil.copyfileobj(raw, out)
            count += 1
    if not count:
        raise ValueError(f"No expected files found in {archive}")
    marker.write_text(tag)


def benchmark_assets():
    source = LOCAL / "upstream.tar.gz"
    upstream = LOCAL / "upstream"
    data = LOCAL / "bench-release.tar.gz"
    fetch(
        f"https://codeload.github.com/ynulihao/LLMRouterBench/tar.gz/{UPSTREAM}",
        source,
        SOURCE_HASH,
    )
    extract(source, upstream, {"baselines", "config", "common", "generators"}, SOURCE_HASH)
    config = yaml.safe_load((upstream / TRACK).read_text(encoding="utf-8"))
    fetch(
        f"https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/{SNAPSHOT}/bench-release.tar.gz",
        data,
        ARCHIVE_HASH,
        1283503080,
    )
    extract(data, LOCAL / "bench", set(config["baseline"]["filters"]["datasets"]), ARCHIVE_HASH)
