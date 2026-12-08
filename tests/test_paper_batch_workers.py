import subprocess
import sys
from unittest.mock import Mock

import pytest

from experiments.paper_batch_size import calibrate


def test_trial_lock_and_resume(tmp_path, monkeypatch):
    cell = {"id": "lr-b64-v6-s0", "args": ["seed=0"], "batch": 64}
    dest = tmp_path / "trials" / cell["id"]
    dest.mkdir(parents=True)
    train = Mock(side_effect=RuntimeError("interrupted"))
    monkeypatch.setattr(calibrate, "run_one", train)

    # Record locks belong to processes. Use a second process to own the trial.
    script = """
import fcntl, sys
with open(sys.argv[1], "a") as owner:
    fcntl.lockf(owner, fcntl.LOCK_EX)
    print("locked", flush=True)
    sys.stdin.read()
"""
    with subprocess.Popen([sys.executable, "-c", script, str(dest / "trial.lock")],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as owner:
        try:
            assert owner.stdout.readline().strip() == "locked"
            calibrate.run_cell(tmp_path, cell, "ds_path=data", tmp_path, skip_busy=True)
            train.assert_not_called()
        finally:
            owner.communicate(timeout=10)

    with pytest.raises(RuntimeError, match="interrupted"):
        calibrate.run_cell(tmp_path, cell, "ds_path=data", tmp_path, skip_busy=True)

    def finish(source, args, output, steps):
        assert args == ["seed=0", "ds_path=data"]
        assert steps == calibrate.TRAIN_TOKENS // (512 * 64)
        calibrate.write_json(output / "result.json", {"steps": steps})

    train.side_effect = finish
    calibrate.run_cell(tmp_path, cell, "ds_path=data", tmp_path, skip_busy=True)
    calibrate.run_cell(tmp_path, cell, "ds_path=data", tmp_path, skip_busy=False)
    assert train.call_count == 2


def test_workers_require_identical_manifests(tmp_path):
    cells = [{"id": "first"}, {"id": "second"}]
    calibrate.check_manifest(tmp_path, cells)
    calibrate.check_manifest(tmp_path, cells)
    with pytest.raises(ValueError, match="Existing sweep differs"):
        calibrate.check_manifest(tmp_path, list(reversed(cells)))
