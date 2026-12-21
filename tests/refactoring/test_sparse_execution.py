"""Caller-owned input must survive every sparse calibration pass."""
import pytest
import torch
from torch import nn

from fedcore.algorithm.low_rank.coupled_layers import ReferenceMLP
from fedcore.algorithm.pruning.sparse.channels import SoLASpec
from fedcore.algorithm.pruning.sparse.execution import transform_sparse
from fedcore.algorithm.pruning.sparse.specs import HASSLEFreeSpec, SparseDomainError


@pytest.mark.parametrize("fail", [False, True])
def test_each_target_gets_fresh_calibration_even_on_failure(fail):
    observed = []

    class InPlaceShift(nn.Module):
        def forward(self, x):
            observed.append(x.clone())
            x.add_(1)
            if fail and len(observed) == 2:
                raise RuntimeError("interrupted second pass")
            return x

    model = nn.Sequential(InPlaceShift(), nn.Linear(8, 4), nn.Linear(4, 2))
    calibration = torch.arange(-16., 16.).reshape(4, 8)
    original = calibration.clone()
    spec = HASSLEFreeSpec(outer_steps=1, inner_steps=0)
    if fail:
        with pytest.raises(SparseDomainError, match="Calibration"):
            transform_sparse(model, "hassle_free", spec, calibration=calibration)
    else:
        transform_sparse(model, "hassle_free", spec, calibration=calibration)
    assert torch.equal(calibration, original)
    assert len(observed) == 2
    assert all(torch.equal(batch, original) for batch in observed)


def test_calibration_copy_must_fit_workspace_before_forward():
    model = ReferenceMLP(4, 8)
    model.register_forward_pre_hook(lambda *_: pytest.fail("over-budget calibration ran"))
    batch = torch.ones(3, 4)
    spec = SoLASpec(max_workspace_bytes=batch.numel() * batch.element_size() - 1)
    with pytest.raises(SparseDomainError, match="workspace") as error:
        transform_sparse(model, "sola", spec, calibration=batch)
    assert error.value.code == "resource_limit"
