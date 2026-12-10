import csv
import json

import pytest

from experiments.paper_batch_size import readout


def write_trial(root, seed, loss, late_loss):
    trial = dict(id=f"b2-b4096-v6-s{seed}", seed=seed, axis="b2", value=0.96946, batch=4096)
    folder = root / "trials" / trial["id"]
    folder.mkdir(parents=True)
    tokens = 4096 * 512
    steps = 598310400 // tokens
    config = {"seed": seed, "model.T": 512, "model.V": 50257, "opt.batch_size": 4096,
              "opt.optimizer": "adamw", "opt.b2": 0.96946, "opt.microbatch_size": 16,
              "opt.grad_acc_steps": 256, "opt.warmup_frac": 0.05, "log_every_tokens": 3 * tokens,
              "num_tokens_train": 598310400, "num_tokens_valid": 20000000}
    result = dict(steps=steps, upstream=readout.UPSTREAM_REVISION, eval_loss=loss,
                  status="diverged" if loss is None else "complete")
    # Warmup ends at step 14. The window ending at 15 overlaps warmup.
    losses = {15: 50, 18: late_loss}
    history = [dict(step=i, train_loss=losses.get(i, 4), train_tokens_seen=i * tokens)
               for i in range(3, steps + 1, 3)]
    history.append(dict(step=steps, eval_loss=loss))
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "result.json").write_text(json.dumps(result))
    (folder / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
    return trial, result, folder


def test_readout_distinguishes_finite_failures_and_recoveries(tmp_path, capsys):
    cases = [(4, 4), (5, 100), (300, 200), (None, None)]
    trials = [write_trial(tmp_path, i, loss, late)[0] for i, (loss, late) in enumerate(cases)]
    trials.extend({"id": f"pending-{i}"} for i in range(len(trials), 1820))
    manifest = dict(upstream=readout.UPSTREAM_REVISION, trials=trials)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    summary, records = tmp_path / "summary.csv", tmp_path / "records.csv"
    readout.readout(tmp_path, summary, records)
    status = json.loads(capsys.readouterr().out)
    assert (status["finite"], status["diverged"], status["pending"]) == (3, 1, 1816)
    assert status["diagnostics"] == {"nonfinite_training": 1, "post_warmup_above_uniform": 2,
                                     "finite_validation_above_uniform": 1}
    group, = csv.DictReader(summary.read_text().splitlines())
    assert float(group["finite_mean_loss"]) == 103
    assert [int(group[f]) for f in readout.FLAGS] == [1, 2, 1]
    rows = list(csv.DictReader(records.read_text().splitlines()))
    assert [row["eval_loss"] for row in rows] == ["4", "5", "300", ""]
    assert [row["post_warmup_above_uniform"] for row in rows] == ["0", "1", "1", "0"]


def test_readout_rejects_missing_training_window(tmp_path):
    trial, result, folder = write_trial(tmp_path, 0, 4, 4)
    path = folder / "history.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[1:]))
    with pytest.raises(ValueError, match="training windows"):
        readout.diagnostics(folder, trial, result)
