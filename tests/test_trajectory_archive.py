from pathlib import Path

import pytest

from experiments.engram.archive import compact, restore


@pytest.mark.parametrize("source", [b"abc", b"abcdef0123456789"])
def test_compact_restores_exact_shard(tmp_path: Path, source):
    ref = tmp_path / "first"
    ref.write_bytes(b"abcdefg")
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(source)
    compact(shard, ref)
    assert not shard.exists()
    archive = shard.with_suffix(".safetensors.xor.gz")
    restore(archive, ref)
    assert shard.read_bytes() == source
    shard.unlink()
    ref.write_bytes(b"zzzzzzzz")
    with pytest.raises(ValueError, match="verification failed"):
        restore(archive, ref)
    assert not shard.exists() and archive.is_file()
