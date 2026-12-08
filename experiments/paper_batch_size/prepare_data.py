"""Prepare the exact prefix of the authors' FineWeb-Edu token file used by Figure 4."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

from huggingface_hub import hf_hub_download

REVISION = "440d9d739f970c5d80492e12e81d63d60622ca30"


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "prepare.lock").open("a") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        prepare_locked(output)


def prepare_locked(output):
    final = output / "finewebedu_gpt2.bin"
    receipt = output / "data.json"
    if receipt.exists() and final.is_file():
        metadata = json.loads(receipt.read_text())
        if metadata["revision"] == REVISION and final.stat().st_size == 2 * metadata["tokens"]:
            return
    tokens = 0
    files = []
    temporary = final.with_suffix(f".{os.getpid()}.part")
    try:
        with temporary.open("wb") as dest:
            for index in range(1, 8):
                filename = f"finewebedu_train_{index:06}.bin"
                path = hf_hub_download("kjj0/finewebedu10B-gpt2", filename, repo_type="dataset", revision=REVISION)
                with open(path, "rb") as src:
                    magic, version, count = struct.unpack("<iii", src.read(12))
                    if (magic, version) != (20240520, 1) or os.path.getsize(path) != 1024 + 2 * count:
                        raise ValueError(f"Invalid shard {filename}")
                    src.seek(1024)
                    shutil.copyfileobj(src, dest, 1024 * 1024)
                    tokens += count
                    files.append(filename)
        if tokens < 598310400 + 20000000:
            raise ValueError(f"Insufficient tokens: {tokens}")
        with temporary.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        temporary.replace(final)
        meta = {"revision": REVISION, "shards": files, "tokens": tokens, "sha256": checksum}
        pending = receipt.with_suffix(".tmp")
        pending.write_text(json.dumps(meta, indent=2) + "\n")
        pending.replace(receipt)
        print(json.dumps(meta), flush=True)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
