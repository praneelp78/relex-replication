"""Bound host traffic on refresh steps by buffering compact activation rows."""

import torch


class StagedGram:
    """Keep the same FP32 products and addition order as the eager CPU accumulator."""

    def __init__(self, chunk):
        if type(chunk) is not int or chunk < 2:
            raise ValueError("Gram staging requires at least two microbatches")
        self.chunk = chunk
        self.count = 0
        self.pending = []
        self.total = None

    def add(self, rows):
        self.count += rows.shape[0]
        if len(self.pending) + 1 < self.chunk:
            # Save the original dtype. On CPU, take a copy so views cannot change.
            self.pending.append(rows.detach().to("cpu", copy=True))
        else:
            self.total = self._sum(rows.device, rows).cpu()

    def _sum(self, device, last=None):
        total = self.total.to(device) if self.total is not None else None
        if last is not None:
            self.pending.append(last)
        with torch.autocast(device_type=device.type, enabled=False):
            for batch in self.pending:
                x = batch.to(device).float()
                gram = x.T @ x
                if total is None:
                    total = gram
                else:
                    total.add_(gram)
                del gram, x
        self.pending.clear()
        return total

    def finish(self, device):
        if self.total is None and not self.pending:
            raise ValueError("Cannot finalize an empty Gram accumulator")
        return self._sum(device), self.count
