import pytest
import torch

from experiments.engram.check_adamw import check
from relex_replication.host_adamw import HostStateAdamW


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("foreach", [False, True])
def test_host_staging_matches_pytorch(dtype, foreach):
    check("cpu", dtype, foreach)


def test_host_adamw_accepts_resident_state_and_rejects_wrong_shape():
    param = torch.nn.Parameter(torch.ones(3, 2))
    adamw = torch.optim.AdamW([param])
    param.grad = torch.ones_like(param)
    adamw.step()
    saved = adamw.state_dict()
    host = HostStateAdamW(torch.optim.AdamW([param]))
    host.load_state_dict(saved)
    assert host.state[param]["step"].item() == 1
    saved["state"][0]["exp_avg"] = torch.ones(2, 3)
    with pytest.raises(ValueError, match="shape"):
        host.load_state_dict(saved)
