import copy

import pytest
import torch

from experiments.iam_extension.gram_trace import differences, digest_tensors


def test_trace_resolves_divergence_in_execution_order():
    batch = dict(prompts="a", completions="b", advantages="c")
    first = dict(step=1, batches=[batch], gradients="g", factor="f", master="m", policy="p")
    trace = dict(initial_policy="init", updates=[first, dict(step=2, batches=[dict(batch)])])
    other = copy.deepcopy(trace)
    assert differences(trace, other) == []
    other["updates"][1]["batches"][0]["completions"] = "d"
    assert differences(trace, other) == ["step 2 completions, differing microbatches [0]"]
    other["updates"][0].update(factor="z", policy="w")
    assert differences(trace, other)[:2] == ["step 1 factor", "step 1 policy"]
    del other["updates"][1]
    with pytest.raises(ValueError):
        differences(trace, other)


def test_parameter_digest_includes_layout_independent_values_and_type():
    x = torch.arange(6, dtype=torch.bfloat16).view(2, 3).T
    digest = digest_tensors([("x", x)])
    assert digest == digest_tensors([("x", x.contiguous())])
    for other in [x.view(torch.int16), x.reshape(6), x + 1, None]:
        assert digest != digest_tensors([("x", other)])


def test_control_repeat_and_staged_manifest(tmp_path):
    import json

    from experiments.iam_extension.gram_trace import report

    batch = dict(prompts="a", completions="b", advantages="c")
    first = dict(step=1, batches=[batch], gradients="g", factor="f", master="m", policy="p")
    paths = [tmp_path / name for name in ("a", "b", "c")]
    for i, path in enumerate(paths):
        path.mkdir()
        settings = {} if i < 2 else dict(gram_chunk=16)
        training = dict(input_aware_muon=settings, grpo=dict(max_steps=2))
        trace = dict(initial_policy="init", updates=[first, dict(step=2, batches=[batch])])
        (path / "run.json").write_text(json.dumps(dict(config=dict(training=training))))
        (path / "trace.json").write_text(json.dumps(trace))
        (path / "final.json").write_text(json.dumps(dict(steps=2, policy_sha256="sha")))
    assert all(not item["differences"] and item["final_policy_identical"] for item in report(paths))
    with pytest.raises(ValueError):
        report(paths[::-1])
