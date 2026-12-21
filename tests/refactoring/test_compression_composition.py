"""Public facade and checked transition contracts for finite G5 composition."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from fedcore.algorithm.low_rank import candidate_storage, compression_composition
from fedcore.algorithm.low_rank.compression_composition import (
    AddResidual, CheckedComposition, CompositionRecipe, CompositionRequest,
    CompositionSuccess, FinalFormat, LowRank, MaterializeDense, PruneMask,
    QuantizeRemapped, Representation, execute_composition, prepare_composition,
)
from fedcore.algorithm.low_rank.coupled_layers import ReferenceAttention, ReferenceMLP
from fedcore.algorithm.low_rank.low_rank_opt import LowRankModel
from fedcore.algorithm.low_rank.plans import ValidationFailure
from fedcore.algorithm.low_rank.projection_layers import CTRLinearSum, ReLUFactorizedLinear
from fedcore.algorithm.low_rank.structured_layers import FactorizedLinear


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def source():
    with torch.random.fork_rng(devices=[]):
        model = nn.Sequential(nn.Linear(4, 3, dtype=torch.float64)).eval()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[3., 1., -2., .5], [1., -2., .25, 4.],
                                          [2., .5, 1., -1.]], dtype=torch.float64))
        model[0].bias.copy_(torch.tensor([.1, -.2, .3], dtype=torch.float64))
    return model


def request(*steps, **options):
    return CompositionRequest((CompositionRecipe("0", steps),), **options)


def result(model, *steps):
    checked = prepare_composition(model, request(*steps))
    assert type(checked) is CheckedComposition, checked
    output = execute_composition(model, checked)
    assert type(output) is CompositionSuccess, output
    return output


def weight(layer):
    inputs = torch.eye(layer.in_features, dtype=torch.float64)
    zero = layer(torch.zeros(1, layer.in_features, dtype=torch.float64))
    return (layer(inputs) - zero).T.detach().numpy()


def test_remapping_and_rank_truncation_do_not_commute_and_record_both_orders():
    model = source()
    quantize = QuantizeRemapped(tail_dtype="float64", scale_dtype="float64", compute_dtype="float64")
    quantized = result(model, quantize)
    quantize_then_rank = result(model, quantize, MaterializeDense(), LowRank(1))
    rank_then_quantize = result(model, LowRank(1), quantize)
    u, singular, vh = np.linalg.svd(weight(quantized.model[0]), full_matrices=False)
    oracle = (u[:, :1] * singular[:1]) @ vh[:1]
    np.testing.assert_allclose(weight(quantize_then_rank.model[0]), oracle, rtol=2e-13, atol=2e-13)
    assert np.max(np.abs(weight(quantize_then_rank.model[0]) - weight(rank_then_quantize.model[0]))) > 1e-4
    assert quantize_then_rank.fingerprint != rank_then_quantize.fingerprint
    assert "reconstruct_then_SVD" in rank_then_quantize.history[-1].semantics
    transitions = quantize_then_rank.workflow.transitions
    assert [item.output_state.representation for item in transitions] == [
        Representation.PACKED_FACTORS, Representation.DENSE, Representation.REAL_FACTORS]
    assert transitions[1].output_state.rank is None
    assert transitions[1].output_state.runtime == "cpu_float"


def test_ordered_transitions_are_metadata_bound_and_revalidated_before_execution(monkeypatch):
    model = source()
    checked = prepare_composition(model, request(LowRank(1), MaterializeDense(), PruneMask((0,))))
    assert type(checked) is CheckedComposition
    forged_transition = replace(checked.transitions[-1], output_state=replace(
        checked.transitions[-1].output_state, representation=Representation.PACKED_FACTORS))
    forged = replace(checked, transitions=(*checked.transitions[:-1], forged_transition))

    def forbidden(*args, **kwargs):
        pytest.fail("Forged metadata reached a solver")

    monkeypatch.setattr(torch.linalg, "svd", forbidden)
    output = execute_composition(model, forged)
    assert type(output) is ValidationFailure
    assert output.violations[0].code == "StaleComposition"


def test_public_facade_publishes_success_and_leaves_prior_state_on_refusal():
    model = source()
    facade = LowRankModel.__new__(LowRankModel)
    registry_calls = []
    facade._model_id_before, facade._model_id_after = "before", "after"
    facade._model_before_cached, facade._model_after_cached = "before", "after"
    facade._fedcore_id = "composition-test"
    facade._registry = SimpleNamespace(register_changes=lambda **options: registry_calls.append(options))
    facade.transform_result = "previous"
    facade.trainer = SimpleNamespace(model=model)
    checked = facade.prepare_compression_composition(model, request(LowRank(1)))
    good = facade.compress_composition(model, checked)
    assert type(good) is CompositionSuccess
    assert facade.model_before is model and facade.model_after is good.model
    assert facade.trainer.model is good.model
    assert facade.trainer._fedcore_requires_optimizer_rebuild
    assert len(registry_calls) == 2
    prior = facade.transform_result
    with torch.no_grad():
        model[0].weight.add_(1)
    refused = facade.compress_composition(model, checked)
    assert type(refused) is ValidationFailure
    assert facade.model_after is good.model and facade.transform_result is prior
    assert len(registry_calls) == 2


@pytest.mark.parametrize("steps", [(AddResidual(1), AddResidual(1)),
    (LowRank(1), PruneMask((0,))), (QuantizeRemapped(compute_dtype="float64"), LowRank(1))])
def test_unsupported_transitions_are_refused_before_transform(monkeypatch, steps):
    model = source()
    monkeypatch.setattr(torch.linalg, "svd", lambda *args, **kwargs: pytest.fail("Solver called during validation"))
    output = prepare_composition(model, request(*steps))
    assert type(output) is ValidationFailure
    assert output.violations[0].code == "UnsupportedTransition"


def test_finite_grammar_rejects_sparse_backend_and_unknown_export_without_effects(monkeypatch):
    @dataclass(frozen=True)
    class PhysicalSparse:
        format: str = "csr"

    model = source()
    monkeypatch.setattr(torch.linalg, "svd", lambda *args, **kwargs: pytest.fail("Unsupported branch transformed"))
    sparse = prepare_composition(model, request(PhysicalSparse()))
    assert type(sparse) is ValidationFailure and sparse.violations[0].code == "UnsupportedCapability"
    onnx = prepare_composition(model, request(LowRank(1), export_format="onnx"))
    assert type(onnx) is ValidationFailure and onnx.violations[0].code == "UnsupportedExport"
    supported = prepare_composition(model, request(LowRank(1), export_format=FinalFormat.CHECKPOINT))
    assert type(supported) is CheckedComposition


@pytest.mark.parametrize("change", ["nonpersistent", "extra_persistent", "method"])
def test_unsupported_source_export_state_is_refused_before_transform(monkeypatch, change):
    model = source()
    if change == "nonpersistent":
        model[0].register_buffer("cache", torch.ones(3), persistent=False)
    elif change == "extra_persistent":
        model[0].register_buffer("indices", torch.arange(3))
    else:
        model[0].state_dict = lambda *args: {}
    monkeypatch.setattr(torch.linalg, "svd", lambda *args, **kwargs: pytest.fail("Unsupported state transformed"))
    output = prepare_composition(model, request(LowRank(1)))
    assert type(output) is ValidationFailure
    assert output.violations[0].code in ("UnsupportedExport", "UnsupportedCapability")


def test_module_aliases_are_replaced_together_but_duplicate_alias_recipes_are_refused():
    model = source()
    model.add_module("alias", model[0])
    checked = prepare_composition(model, request(LowRank(1)))
    assert type(checked) is CheckedComposition
    output = execute_composition(model, checked)
    assert type(output) is CompositionSuccess, output
    assert output.model[0] is output.model.alias
    assert output.storage_bytes == 8 * (4 + 3 + 3)
    duplicate = CompositionRequest((CompositionRecipe("0", (LowRank(1),)),
                                    CompositionRecipe("alias", (LowRank(1),))))
    rejected = prepare_composition(model, duplicate)
    assert type(rejected) is ValidationFailure
    assert rejected.violations[0].code == "OverlappingScopes"


@pytest.mark.parametrize("placement", ["root", "sequential"])
def test_nonexecutable_collections_are_refused_as_final_inference_positions(monkeypatch, placement):
    collection = nn.ModuleDict({"projection": source()[0]})
    if placement == "root":
        model, path = collection, "projection"
    else:
        model, path = nn.Sequential(collection), "0.projection"
    monkeypatch.setattr(torch.linalg, "svd", lambda *args, **kwargs: pytest.fail("Nonexecutable graph transformed"))
    output = prepare_composition(model, CompositionRequest((CompositionRecipe(path, (LowRank(1),)),)))
    assert type(output) is ValidationFailure
    assert output.violations[0].code == "UnsupportedExport"


def test_checkpoint_cannot_drop_an_undeclared_child_without_tensor_state(monkeypatch):
    model = source()
    with torch.random.fork_rng(devices=[]):
        model.add_module("unchanged", nn.Linear(3, 3, dtype=torch.float64))
    model.unchanged.add_module("extra", nn.ReLU())
    monkeypatch.setattr(torch.linalg, "svd", lambda *args, **kwargs: pytest.fail("Lossy graph transformed"))
    output = prepare_composition(model, request(LowRank(1)))
    assert type(output) is ValidationFailure
    assert output.violations[0].code == "UnsupportedExport"
    assert "module graph" in output.violations[0].message


@pytest.mark.parametrize("invalid_bias", [torch.zeros(3, dtype=torch.float32),
                                        torch.zeros(4, dtype=torch.float64)])
def test_source_real_factors_require_bias_shape_and_dtype_compatible_with_weights(monkeypatch, invalid_bias):
    with torch.random.fork_rng(devices=[]):
        layer = FactorizedLinear(4, 3, 1, dtype=torch.float64)
    layer.left.bias = nn.Parameter(invalid_bias.clone())
    model = nn.Sequential(layer).eval()
    monkeypatch.setattr(torch.linalg, "svd", lambda *args, **kwargs: pytest.fail("Invalid factor bias reached solver"))
    output = prepare_composition(model, request(MaterializeDense(), LowRank(1)))
    assert type(output) is ValidationFailure
    assert output.violations[0].code == "UnsupportedCapability"


@pytest.mark.parametrize("operation", [LowRank(2), QuantizeRemapped(), AddResidual(1)])
def test_factor_parent_requires_dense_left_at_export_only(monkeypatch, operation):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = FactorizedLinear(8, 8, 4).eval()
    request_left = CompositionRequest((CompositionRecipe("left", (operation,)),))
    with monkeypatch.context() as patch:
        patch.setattr(compression_composition, "_svd", lambda *args: pytest.fail("Unexpected SVD"))
        patch.setattr(compression_composition, "_apply", lambda *args: pytest.fail("Unexpected transform"))
        rejected = prepare_composition(model, request_left)
    assert type(rejected) is ValidationFailure
    assert rejected.violations[0].code == "UnsupportedExport"
    assert rejected.violations[0].path == "left"
    for path, steps in [("right", (operation,)), ("left", (operation, MaterializeDense()))]:
        checked = prepare_composition(model, CompositionRequest((CompositionRecipe(path, steps),)))
        assert type(checked) is CheckedComposition, checked
        outcome = execute_composition(model, checked)
        assert type(outcome) is CompositionSuccess, outcome
        assert type(outcome.model.left) is nn.Linear
        assert torch.isfinite(outcome.model(torch.eye(8))).all()


def test_export_checks_every_alias_and_enclosing_checkpoint_constructor(monkeypatch):
    with torch.random.fork_rng(devices=[]):
        factors = FactorizedLinear(8, 8, 4)
        alias = nn.Sequential(factors.left, factors)
        mlp = ReferenceMLP(8, 8)
        mlp.up_proj = FactorizedLinear(8, 8, 4)
        cases = [
            (alias, "0", LowRank(2), "1.left"),
            (ReLUFactorizedLinear(8, 8, 4), "right", LowRank(2), "right"),
            (CTRLinearSum({"x": 8}, 8), "blocks.x", LowRank(2), "blocks.x"),
            (mlp, "up_proj.right", LowRank(2), "up_proj.right"),
            (mlp, "down_proj", AddResidual(1), "down_proj"),
            (ReferenceAttention(8, 2, 2, 4), "q_proj", QuantizeRemapped(), "q_proj"),
        ]
    monkeypatch.setattr(compression_composition, "_apply", lambda *args: pytest.fail("Unexpected transform"))
    for model, path, operation, failed_path in cases:
        checked = prepare_composition(model, CompositionRequest((CompositionRecipe(path, (operation,)),)))
        assert type(checked) is ValidationFailure, path
        assert checked.violations[0].code == "UnsupportedExport"
        assert checked.violations[0].path == failed_path


@pytest.mark.parametrize("path", ["", "up_proj"])
def test_root_and_reference_linear_allow_real_factors(path):
    with torch.random.fork_rng(devices=[]):
        model = ReferenceMLP(8, 8) if path else nn.Linear(8, 8)
    checked = prepare_composition(model, CompositionRequest((CompositionRecipe(path, (LowRank(2),)),)))
    assert type(checked) is CheckedComposition, checked
    outcome = execute_composition(model, checked)
    assert type(outcome) is CompositionSuccess, outcome
    assert type(outcome.model.get_submodule(path)) is FactorizedLinear
    assert torch.isfinite(outcome.model(torch.eye(8))).all()


@pytest.mark.parametrize("count,rows,cols", [(2, 4, 4), (16, 8192, 512)])
def test_peak_includes_staged_replacements_and_final_checkpoint(monkeypatch, count, rows, cols):
    dimensions = ((cols, rows), (rows, cols)) * (count // 2)
    with torch.random.fork_rng(devices=[]):
        model = nn.Sequential(*(FactorizedLinear(n, m, 1, bias=False, dtype=torch.float64)
                                for n, m in dimensions)).eval()
    recipes = tuple(CompositionRecipe(str(i), (MaterializeDense(),)) for i in range(count))
    rss = 128 * 1024**2
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=rss))
    monkeypatch.setattr(candidate_storage, "psutil", SimpleNamespace(Process=lambda pid: process))
    monkeypatch.setattr(compression_composition, "_apply", lambda *args: pytest.fail("Unexpected decode"))

    dense_bytes = 8 * rows * cols
    source_bytes = count * 8 * (rows + cols)
    workspace = 64 * (rows * cols + cols**2)
    # Small case is limited by the last decode, large case by checkpoint reload.
    staged = 6 * source_bytes + (count - 1) * dense_bytes + workspace
    final = 6 * count * dense_bytes
    threshold = rss + 64 * 1024**2 + max(staged, final)
    single_scope_limit = rss + 64 * 1024**2 + 6 * source_bytes + workspace
    for limit in [threshold - 1, single_scope_limit]:
        checked = prepare_composition(model, CompositionRequest(recipes, max_peak_bytes=limit))
        assert type(checked) is ValidationFailure
        assert checked.violations[0].code == "ResourceLimitExceeded"
    accepted = prepare_composition(model, CompositionRequest(recipes, max_peak_bytes=threshold))
    assert type(accepted) is CheckedComposition, accepted
    assert accepted.expected_storage_bytes == count * dense_bytes
