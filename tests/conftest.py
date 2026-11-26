import numpy as np
import pytest
import torch

from orbitlite.model import build_model


@pytest.fixture
def model() -> torch.nn.Module:
    """A randomly initialised model with non-trivial BatchNorm statistics, so that
    BN folding and export are actually exercised."""
    torch.manual_seed(0)
    m = build_model()
    g = torch.Generator().manual_seed(0)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.copy_(torch.rand(mod.num_features, generator=g) - 0.5)
            mod.running_var.copy_(torch.rand(mod.num_features, generator=g) + 0.5)
            mod.weight.data.copy_(torch.rand(mod.num_features, generator=g) + 0.5)
            mod.bias.data.copy_(torch.rand(mod.num_features, generator=g) * 0.2 - 0.1)
    return m.eval()


@pytest.fixture
def images() -> np.ndarray:
    from orbitlite.data import generate

    return generate("target", 12, seed=7, workers=1).images
