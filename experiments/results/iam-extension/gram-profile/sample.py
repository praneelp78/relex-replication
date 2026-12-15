"""Observe only the Slurm training step. No model edits or extra CUDA contexts."""

import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pynvml as nv

nv.nvmlInit()
job, tag, seconds, timing = sys.argv[1:]
pids = {
    int(a[0])
    for line in subprocess.check_output(["scontrol", "listpids", job], text=True).splitlines()
    if (a := line.split()) and a[0].isdigit()
}
gpu = []
for i in range(nv.nvmlDeviceGetCount()):
    device = nv.nvmlDeviceGetHandleByIndex(i)
    matches = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(device) if p.pid in pids]
    if matches:
        gpu.append((device, matches[0]))
assert len(gpu) == 4, len(gpu)


def cgroup(pid):
    return Path("/sys/fs/cgroup") / Path(f"/proc/{pid}/cgroup").read_text().split("::")[-1].strip().lstrip("/")


cg = cgroup(gpu[0][1])
assert all(cgroup(pid) == cg for _, pid in gpu)


def counters():
    stats = {}
    for key in ("io", "cpu", "memory"):
        for line in (cg / f"{key}.pressure").read_text().splitlines():
            stats[key + "_" + line.split()[0]] = int(line.split("total=")[-1])
    stats["cpu_usec"] = int((cg / "cpu.stat").read_text().splitlines()[0].split()[1])
    stats["rss"] = int((cg / "memory.current").read_text())
    return stats


def measure(d):
    u = nv.nvmlDeviceGetUtilizationRates(d)
    return [
        u.gpu,
        u.memory,
        nv.nvmlDeviceGetPowerUsage(d) // 1000,
        nv.nvmlDeviceGetPcieThroughput(d, nv.NVML_PCIE_UTIL_RX_BYTES),
        nv.nvmlDeviceGetPcieThroughput(d, nv.NVML_PCIE_UTIL_TX_BYTES),
    ]


start = time.monotonic()
print("Sampling", job, len(gpu), time.ctime(), flush=True)
with open(tag + ".jsonl", "x") as f:
    for k in range(int(seconds)):
        if any(not Path(f"/proc/{p}").is_dir() for _, p in gpu):
            break
        snap = dict(t=time.time(), elapsed=time.monotonic() - start, **counters(), gpu=[measure(d) for d, _ in gpu])
        if timing != "-":
            with contextlib.suppress(IndexError, json.JSONDecodeError):
                snap["latest"] = json.loads(Path(timing).read_text().strip().splitlines()[-1])["step"]
        print(json.dumps(snap), file=f, flush=True)
        time.sleep(max(0, start + k + 1 - time.monotonic()))
print("Done", time.ctime())
