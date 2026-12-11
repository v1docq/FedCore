"""Regression tests for scale-relative PSD checks in the P2 profiles."""

from functools import partial

import pytest
import torch

from fedcore.algorithm.low_rank.approximation import NumericalDomainViolation
from fedcore.algorithm.low_rank.plans import MetricPolicy
from fedcore.algorithm.low_rank.statistical_profiles import solve_affine_pca
from fedcore.algorithm.low_rank.statistics import CenteredMoments, StatisticsPassport
from fedcore.algorithm.low_rank.structured_profiles import svdllm_v2_factors


def _affine_pca(weight, covariance):
    passport = StatisticsPassport("checkpoint", "graph", "predecessor", "output", "calibration")
    moments = CenteredMoments(weight.new_tensor([2., 3.]), covariance, passport)
    return solve_affine_pca(weight, None, moments, rank=1)


@pytest.mark.parametrize(
    "solve",
    [partial(svdllm_v2_factors, rank=1, policy=MetricPolicy(ridge=1.)), _affine_pca],
    ids=["svdllm_v2_before_ridge", "affine_pca"],
)
@pytest.mark.parametrize("scale", [1., 1e-20, 5e-324])
def test_p2_rejects_indefinite_matrices_at_every_scale(solve, scale):
    weight = torch.eye(2, dtype=torch.float64)
    matrix = torch.diag(weight.new_tensor([scale, -scale]))
    original = matrix.clone()

    with pytest.raises(NumericalDomainViolation, match="positive semidefinite"):
        solve(weight, matrix)

    assert torch.equal(matrix, original)


@pytest.mark.parametrize("scale", [1., 1e-20, 5e-324])
def test_p2_preserves_the_supported_direction_at_small_scale(scale):
    weight = torch.eye(2, dtype=torch.float64)
    # The negative eigenvalue is at roundoff scale or rounds to zero.
    matrix = torch.diag(weight.new_tensor([scale, -scale * torch.finfo(weight.dtype).eps]))
    expected = torch.diag(weight.new_tensor([1., 0.]))

    v2 = svdllm_v2_factors(weight, matrix, rank=1)
    pca = _affine_pca(weight, matrix)

    torch.testing.assert_close(v2.matrix(), expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(pca.approximation, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(pca.bias, weight.new_tensor([0., 3.]), rtol=0, atol=0)
    assert v2.diagnostics["moment_rank"] == pca.factors.moment_rank == 1
    assert v2.diagnostics["spectral_tail_squared"] == pca.factors.weighted_error_squared == 0
