"""Compare one layer of an IAM refresh, including both directions of PCIe transfer."""

import json
import time
from statistics import median

import torch

from relex_replication.staged_gram import StagedGram


def compute(inputs, chunk):
    if chunk == 1:
        total = None
        for batch in inputs:
            x = batch.float()
            gram = (x.T @ x).cpu()
            if total is None:
                total = gram
            else:
                total.add_(gram)
        return total.cuda()
    accumulator = StagedGram(chunk)
    for batch in inputs:
        accumulator.add(batch)
    total, count = accumulator.finish(inputs[0].device)
    assert count == sum(len(x) for x in inputs)
    return total


def measure(width, tokens, batches):
    inputs = [
        torch.randn(tokens + (i % 5 - 2) * 64, width, device="cuda", dtype=torch.bfloat16) for i in range(batches)
    ]
    expected = compute(inputs, 1)
    timings = {1: [], 4: [], 8: [], 16: []}
    for repeat in range(4):
        for chunk in timings if repeat % 2 == 0 else reversed(timings):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            initial = torch.cuda.memory_allocated()
            start = time.perf_counter()
            result = compute(inputs, chunk)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            extra = torch.cuda.max_memory_allocated() - initial
            if not torch.equal(expected.view(torch.int32), result.view(torch.int32)):
                raise ValueError(f"FP32 sum changed for width {width} at chunk {chunk}")
            del result
            if repeat:
                timings[chunk].append(elapsed)
            print(
                json.dumps(
                    dict(
                        width=width,
                        tokens=tokens,
                        batches=batches,
                        chunk=chunk,
                        repeat=repeat,
                        seconds=elapsed,
                        extra_gpu_bytes=extra,
                        exact=True,
                    )
                ),
                flush=True,
            )
    print("median", width, {c: median(v) for c, v in timings.items()}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for shape in ((9728, 2112, 32), (12288, 1280, 64), (4096, 1280, 64)):
        measure(*shape)
