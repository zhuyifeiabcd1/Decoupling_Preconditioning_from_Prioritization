import pytest
import torch

from zca_rae.ema import EMA


def test_ema_update_after_cpu_checkpoint_load_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to cover checkpoint CPU -> CUDA resume")

    model = torch.nn.Linear(4, 3).cuda()
    ema = EMA(model, decay=0.9)
    sd = ema.state_dict()
    sd["shadow"] = {k: v.cpu() for k, v in sd["shadow"].items()}

    resumed = EMA(model, decay=0.9)
    resumed.load_state_dict(sd)
    assert {v.device.type for v in resumed.shadow.values()} == {"cpu"}

    resumed.update(model)
    assert {v.device.type for v in resumed.shadow.values()} == {"cuda"}
