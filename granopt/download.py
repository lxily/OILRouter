"""HTTPS downloads with resumable chunks and content verification."""

import hashlib
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, dest: Path, expected: str, size: int = 0):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha(dest) == expected:
        return
    tmp = dest.with_suffix(dest.suffix + ".partial")
    if not size:
        with urlopen(url, timeout=90) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f)
    else:
        directory = dest.with_name(dest.name + ".chunks")
        directory.mkdir(exist_ok=True)
        block = 8 * 1024 * 1024
        offsets = list(range(0, size, block))

        def chunk(start):
            path = directory / str(start)
            end = min(size, start + block) - 1
            for retry in range(6):
                pos = start + (path.stat().st_size if path.exists() else 0)
                if pos == end + 1:
                    return path
                req = Request(url, headers={"Range": f"bytes={pos}-{end}"})
                try:
                    with urlopen(req, timeout=75) as response:
                        if response.headers.get("Content-Range") != f"bytes {pos}-{end}/{size}":
                            raise ValueError("Unexpected range from the data host")
                        with path.open("ab") as out:
                            shutil.copyfileobj(response, out, length=128 * 1024)
                    if path.stat().st_size == end - start + 1:
                        return path
                except (TimeoutError, OSError) as e:
                    print(f"Retrying offset {pos} ({type(e).__name__})", flush=True)
                time.sleep(1 + retry * 2)
            raise OSError(f"Incomplete download at byte {start}, rerun prepare to resume")

        with ThreadPoolExecutor(8) as pool, tmp.open("wb") as out:
            for i, piece in enumerate(pool.map(chunk, offsets)):
                with piece.open("rb") as stream:
                    shutil.copyfileobj(stream, out)
                if (i + 1) % 10 == 0:
                    print(f"{dest.name}: {i + 1}/{len(offsets)} chunks", flush=True)
    if sha(tmp) != expected:
        raise ValueError(f"SHA-256 mismatch on {dest.name}, stopped before extraction")
    tmp.replace(dest)
    if size:
        for offset in offsets:
            (directory / str(offset)).unlink()
        directory.rmdir()
    print("Verified", dest.name, flush=True)
