import pytest
import torch
from torch import nn

from fedcore.algorithm.low_rank.coupled_profiles import mode_product_factors
from fedcore.algorithm.low_rank.projection_profiles import espace_statistics, select_espace_projector
from fedcore.algorithm.low_rank.projection_recovery import PELARecoveryObjective
from fedcore.algorithm.low_rank.projection_specs import ESPACE, PELA
from fedcore.algorithm.low_rank.statistics import StatisticsPassport
from fedcore.algorithm.low_rank.structured_layers import FactorizedLinear


@pytest.mark.parametrize("inplace", [False, True])
def test_pela_feature_loss_and_gradient_use_pre_relu_outputs(inplace):
    student = nn.Sequential(FactorizedLinear(1, 1, 1, bias=False), nn.ReLU(inplace))
    teacher = nn.Sequential(nn.Linear(1, 1, bias=False), nn.ReLU(inplace))
    with torch.no_grad():
        student[0].left.weight.fill_(-2)
        student[0].right.weight.fill_(1)
        teacher[0].weight.fill_(-1)
    x = torch.ones(1, 1)
    spec = PELA(block_map=(("0", "0"),), regularizer_weight=0.)
    with PELARecoveryObjective(student, teacher, spec, ("0",)) as objective:
        loss = objective(student, x, torch.zeros_like(x))
        loss.backward()
    # Both task predictions vanish. The feature difference is -2 - (-1).
    assert loss.item() == 0.5
    assert student[0].left.weight.grad.item() == -1.
    assert student[0].right.weight.grad.item() == 2.


def test_mode_product_error_retains_small_discarded_component():
    x = torch.eye(2, dtype=torch.float64)
    left = torch.diag(x.new_tensor([2**30, 1]))
    pair = mode_product_factors(left, x, x, 1)
    residual = x @ left.T - x @ pair.right.T @ pair.left.T
    assert pair.diagnostics["weighted_error_squared"] == residual.square().sum().item() == 1.
    assert pair.diagnostics["spectral_tail_squared"] == 1.


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_espace_normalization_preserves_nonzero_rows_at_extreme_scales(scale):
    rows = torch.tensor([[scale, 0.], [scale, 0.], [0., 1.]], dtype=torch.float64)
    passport = StatisticsPassport("checkpoint", "graph", "before", "input", "data")
    stats = espace_statistics(rows, passport, ESPACE(criterion="nmse", zero_policy="error"))
    assert stats.zero_vectors == 0
    torch.testing.assert_close(stats.matrix, torch.diag(rows.new_tensor([2., 1.])) / 3)
    p = select_espace_projector(stats, 1).basis
    torch.testing.assert_close(p @ p.T, torch.diag(rows.new_tensor([1., 0.])))


def test_pela_teacher_and_student_use_independent_inputs():
    student = nn.Sequential(nn.LeakyReLU(.5, inplace=True), FactorizedLinear(1, 1, 1, bias=False))
    teacher = nn.Sequential(nn.LeakyReLU(.5, inplace=True), nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        student[1].left.weight.fill_(1)
        student[1].right.weight.fill_(1)
        teacher[1].weight.fill_(1)
    x = torch.tensor([[-2.]])
    spec = PELA(block_map=(("1", "1"),), regularizer_weight=0.)
    objective = PELARecoveryObjective(student, teacher, spec, ("1",))
    objective.validate_features(x)
    assert x.item() == -2
    with objective:
        loss = objective(student, x, torch.zeros_like(x))
        loss.backward()
    assert x.item() == -2
    assert loss.item() == 1
    assert student[1].left.weight.grad.item() == 2
