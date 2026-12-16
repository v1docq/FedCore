"""Independent numerical/provenance witnesses found during the P2 review."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from fedcore.algorithm.low_rank.method_execution import MethodProfileError, transform_method
from fedcore.algorithm.low_rank.method_specs import AFM, ASVD, DRONE, EoRA, FWSVD, MixedRank, SVDLLMV1


def test_author_eora_snapshot_distinguishes_batch_dependent_statistics():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        generator = torch.Generator().manual_seed(204)
        reference = nn.Sequential(nn.Linear(3, 2, bias=False)).double().eval()
        with torch.no_grad():
            reference[0].weight.copy_(torch.randn((2, 3), generator=generator, dtype=torch.float64))
        base = deepcopy(reference)
        with torch.no_grad():
            base[0].weight.zero_()
        inputs = torch.randn((12, 3), generator=generator, dtype=torch.float64)
        spec = EoRA(gram_update_version="author_fixed_n_v1")

        def execute(batch_size):
            return transform_method(reference, inputs, spec, rank=1,
                                    target_paths=("0",), base_model=base, batch_size=batch_size)

        first, second, repeated = execute(3), execute(4), execute(3)
        a, b, again = (result.evidence["layers"][0] for result in (first, second, repeated))
        assert len(a["numerics"]["updates"]) == 4
        assert len(b["numerics"]["updates"]) == 3
        assert float((first.model(inputs)-second.model(inputs)).abs().max()) > 1e-6
        assert a["snapshot_id"] != b["snapshot_id"]
        assert a["snapshot_id"] == again["snapshot_id"]
        torch.testing.assert_close(first.model(inputs), repeated.model(inputs), rtol=0, atol=0)
    finally:
        torch.set_num_threads(previous_threads)


def test_mixed_rank_budgets_main_and_residual_and_dense_eora_refuses_fraction():
    layer = nn.Linear(8, 8, bias=False, dtype=torch.float64)
    rows = torch.randn(10, 8, dtype=torch.float64)
    with pytest.raises(MethodProfileError, match="BudgetInfeasible"):
        transform_method(layer, rows, MixedRank(), parameter_fraction=.49)
    for fraction, budget in ((.5, 32), (.75, 48)):
        result = transform_method(layer, rows, MixedRank(), parameter_fraction=fraction)
        assert sum(p.numel() for p in result.model.parameters()) == budget
    with pytest.raises(MethodProfileError, match="BudgetInfeasible"):
        transform_method(layer, rows, EoRA(), base_model=deepcopy(layer), parameter_fraction=.5)


def test_p2_preserves_frozen_operator_and_observation_tensor():
    model = nn.Sequential(nn.LeakyReLU(.5, inplace=True), nn.Linear(4, 4, dtype=torch.float64))
    model[1].requires_grad_(False)
    rows = torch.tensor([[-2., 1., -4., 3.], [1., -2., 3., -4.]], dtype=torch.float64)
    before = rows.clone()
    result = transform_method(model, rows, ASVD(), rank=1)
    assert all(not parameter.requires_grad for parameter in result.model[1].parameters())
    torch.testing.assert_close(rows, before, rtol=0, atol=0)


def test_fisher_snapshot_depends_on_actual_observed_targets():
    torch.manual_seed(7)
    model = nn.Linear(4, 3, bias=False, dtype=torch.float64)
    rows = torch.randn(9, 4, dtype=torch.float64)
    first = transform_method(model, rows, FWSVD(), rank=1, labels=torch.arange(9) % 3)
    second = transform_method(model, rows, FWSVD(), rank=1, labels=torch.zeros(9, dtype=torch.long))
    assert first.evidence["layers"][0]["snapshot_id"] != second.evidence["layers"][0]["snapshot_id"]


def test_affine_output_collection_checks_its_own_workspace():
    model = nn.Linear(4, 32)
    rows = torch.randn(4096, 4)
    with pytest.raises(MethodProfileError, match="affine output statistics"):
        transform_method(model, rows, AFM(), rank=1, max_workspace_bytes=150_000)


def test_eora_refuses_base_aliases_that_would_replace_an_unselected_layer():
    reference = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    base = deepcopy(reference)
    base[1] = base[0]
    with pytest.raises(MethodProfileError, match="alias topology"):
        transform_method(reference, torch.ones(8, 4), EoRA(), rank=1, target_paths=("0",), base_model=base)


@pytest.mark.parametrize("spec", [DRONE(), SVDLLMV1()])
def test_sequential_order_probe_preserves_calibration(spec):
    model = nn.Sequential(nn.LeakyReLU(.5, inplace=True), nn.Linear(4, 4, dtype=torch.float64))
    rows = torch.tensor([[-2., 1., -4., 3.], [1., -2., 3., -4.]], dtype=torch.float64)
    original = rows.clone()
    result = transform_method(model, rows, spec, rank=1, target_paths=("1",), batch_size=1)
    torch.testing.assert_close(rows, original, rtol=0, atol=0)
    model[0].inplace = False
    control = transform_method(model, original, spec, rank=1, target_paths=("1",), batch_size=1)
    torch.testing.assert_close(result.model(original.clone()), control.model(original))


@pytest.mark.parametrize("paths", [("0", "1"), ("1", "0")])
def test_alias_ranks_must_agree_before_planning(paths):
    layer = nn.Linear(4, 4)
    model = nn.Sequential(layer, layer)
    rows = torch.eye(4)
    with pytest.raises(MethodProfileError, match="rank.*shared"):
        transform_method(model, rows, ASVD(), ranks={"0": 1, "1": 2}, target_paths=paths)
    result = transform_method(model, rows, ASVD(), ranks={"0": 1, "1": 1}, target_paths=paths)
    assert result.model[0] is result.model[1]
