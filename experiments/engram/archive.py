"""Losslessly compact completed BF16 trajectory shards against step 1, or restore them."""
import argparse
import gzip
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

BLOCK = 8 << 20


def xor_blocks(source, reference):
    with reference.open("rb") as ref:
        while data := source.read(BLOCK):
            left = np.frombuffer(data, dtype=np.uint8).copy()
            right = np.frombuffer(ref.read(len(data)), dtype=np.uint8)
            left[:len(right)] ^= right
            yield left.tobytes()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def compact(path, reference):
    archive = path.with_suffix(".safetensors.xor.gz")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".archiving-", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with path.open("rb") as src, gzip.open(pending, "wb", compresslevel=1) as dst:
            for block in xor_blocks(src, reference):
                dst.write(block)
        expected = digest(path)
        verified = hashlib.sha256()
        with gzip.open(pending, "rb") as src:
            for block in xor_blocks(src, reference):
                verified.update(block)
        if verified.hexdigest() != expected:
            raise ValueError(f"Restored bytes differ for {path}")
        pending.replace(archive)
        archive.with_suffix(".sha256").write_text(expected + "\n")
        path.unlink()  # verified above; raw checkpoint and optimizer states 1 and 500 stay available
    finally:
        pending.unlink(missing_ok=True)


def restore(archive, reference):
    expected = archive.with_suffix(".sha256").read_text().strip()
    target = archive.with_suffix("").with_suffix("")
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Existing {target} differs from archive")
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".restoring-", delete=False) as dst:
        pending = Path(dst.name)
    try:
        with pending.open("wb") as dst, gzip.open(archive, "rb") as src:
            for block in xor_blocks(src, reference):
                dst.write(block)
        if digest(pending) != expected:
            raise ValueError(f"Restore verification failed for {target}")
        os.replace(pending, target)
    finally:
        pending.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["compact", "restore"])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--steps", type=int, nargs="+", help="subset of intermediate snapshot steps")
    args = p.parse_args()
    if args.mode == "compact" and not (args.run / "resume/checkpoint-500/trainer_state.json").is_file():
        p.error("compaction requires the completed training trajectory")
    trajectory = args.run / "trajectory"
    folders = sorted(trajectory.glob("global_step_*"), key=lambda d: int(d.name.split("_")[-1]))
    if not folders:
        p.error("no saved trajectory")
    for folder in folders:
        step = int(folder.name.split("_")[-1])
        if step in {1, 500} or (args.steps and step not in args.steps):
            continue
        if args.mode == "compact":
            for shard in sorted(folder.glob("*.safetensors")):
                compact(shard, trajectory / "global_step_1" / shard.name)
        else:
            for shard in sorted(folder.glob("*.safetensors.xor.gz")):
                restore(shard, trajectory / "global_step_1" / shard.name.removesuffix(".xor.gz"))
        print(f"{args.mode}: {folder}", flush=True)


if __name__ == "__main__":
    main()
