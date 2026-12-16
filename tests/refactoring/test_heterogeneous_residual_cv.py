"""Numerical, checkpoint and ONNX contracts of the bounded G1 Conv2 sum."""
import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from fedcore.algorithm.heterogeneous.backend import (
    BackendContractError, BackendSpec, DeploymentArtifact, export_onnx_qdq, load_deployment)
from fedcore.algorithm.heterogeneous.cv import (
    BlockRecipe, HeterogeneousGene, HeterogeneousGenotype, compile_genotype, execute_float_workflow,
    genotype_from_payload, genotype_payload, prepare_space)
from fedcore.algorithm.heterogeneous.residual_onnx import verify_residual_onnx
from fedcore.algorithm.low_rank.artifacts import (
    ArtifactStoreError, FrozenSpectrumKey, StatisticsSnapshot, StatisticsStore)
from fedcore.algorithm.low_rank.cv_execution import CVWorkflowSuccess
from fedcore.algorithm.low_rank.grammar_execution import NumericalFailure, ResourceFailure, StructuralInvalid
from fedcore.algorithm.low_rank.plans import ValidationFailure
from fedcore.algorithm.pruning.sparse.cv_channels import CifarResNet18, CVResidualConv2
from fedcore.tools.registry.checkpoint_manager import CheckpointManager


@pytest.fixture(scope="module")
def inputs():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        return CifarResNet18().eval(), torch.randn(2, 3, 32, 32)


def workflows(model, calibration, *recipes, region="layer1.0"):
    space = prepare_space(model, calibration, alternatives={region: recipes})
    assert not isinstance(space, ValidationFailure), space
    result = []
    for recipe in recipes:
        genotype = HeterogeneousGenotype((HeterogeneousGene(region, recipe),))
        assert genotype_from_payload(genotype_payload(genotype), space) == genotype
        result.append(compile_genotype(genotype, space))
    return result


def test_correction_reduces_initial_residual_and_zero_recovers_base(inputs):
    model, calibration = inputs
    basic, split_workflow = workflows(model, calibration, BlockRecipe(rank=8),
                                      BlockRecipe(rank=8, correction_rank=4))
    rng = torch.random.get_rng_state()
    split = execute_float_workflow(model, calibration, split_workflow)
    assert torch.equal(torch.random.get_rng_state(), rng)
    base = execute_float_workflow(model, calibration, basic)
    assert isinstance(split, CVWorkflowSuccess), split
    assert isinstance(base, CVWorkflowSuccess), base
    assert split.model.conv2_correction == ("layer1.0", 4)
    assert split.evidence["storage_bytes"] - base.evidence["storage_bytes"] == 4 * 4 * 10 * 64
    assert type(split.model.layer1[0].conv2) is CVResidualConv2
    restored = CheckpointManager(None).deserialize_from_bytes(split.checkpoint_bytes, device="cpu")
    with torch.no_grad():
        torch.testing.assert_close(restored(calibration), split.model(calibration), rtol=0, atol=0)
        conv = restored.layer1[0].conv2
        original = model.layer1[0].conv2.weight.flatten(1).double()
        approximate = conv.base[1].weight.flatten(1).double() @ conv.base[0].weight.flatten(1).double()
        correction = conv.correction[1].weight.flatten(1).double() @ conv.correction[0].weight.flatten(1).double()
        assert torch.linalg.vector_norm(original - approximate - correction) < torch.linalg.vector_norm(original - approximate)
        conv.correction[1].weight.zero_()
        torch.testing.assert_close(restored(calibration), base.model(calibration), rtol=0, atol=0)
    assert model.representation_config()["version"] == 1


def test_correction_rejects_mixed_coordinates_and_excess_rank(inputs):
    model, calibration = inputs
    with pytest.raises(ValueError, match="full input coordinates"):
        BlockRecipe(keep_channels=32, rank=8, correction_rank=4)
    recipe = BlockRecipe(rank=32, correction_rank=32)
    failure = prepare_space(model, calibration, alternatives={"layer1.0": (recipe,)})
    assert isinstance(failure, ValidationFailure) and failure.violations[0].code == "CorrectionStorage"
    recipe = BlockRecipe(rank=8, correction_rank=4)
    failure = prepare_space(model, calibration, alternatives={"layer1.0": (recipe,), "layer1.1": (recipe,)})
    assert isinstance(failure, ValidationFailure) and failure.violations[0].code == "CorrectionScope"


@pytest.mark.parametrize(("ptq", "region"), [(False, "layer1.0"), (True, "layer1.0"), (True, "layer2.0")])
def test_onnx_correction_round_trip_proves_fan_out_and_float_add(inputs, tmp_path, ptq, region):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model, calibration = inputs
    workflow, = workflows(model, calibration, BlockRecipe(rank=8, correction_rank=4, ptq=ptq), region=region)
    result = execute_float_workflow(model, calibration, workflow)
    artifact = export_onnx_qdq(result.model, calibration, workflow, tmp_path / "deploy",
                               spec=BackendSpec(max_batch_size=2, opt_batch_size=2))
    assert isinstance(artifact, DeploymentArtifact), artifact
    loaded = load_deployment(artifact.manifest_path)
    assert np.isfinite(loaded(calibration.numpy())).all() and len(artifact.evidence["selected_conv_paths"]) == (3 if ptq else 0)
    graph = onnx.load(artifact.model_path)
    legacy = {key: value for key, value in artifact.evidence["representation"].items() if key != "conv2_correction"}
    legacy["version"] = 1
    with pytest.raises(BackendContractError, match="versioned declaration"):
        verify_residual_onnx(graph, legacy, artifact.evidence["selected_conv_nodes"])
    shifted = copy.deepcopy(graph)
    first = next(node for node in shifted.graph.node if region + ".conv2.correction.0.weight" in node.input)
    next(attr for attr in first.attribute if attr.name == "pads").ints[:] = (0, 1, 2, 1)
    with pytest.raises(BackendContractError, match="spatial coordinates"):
        verify_residual_onnx(shifted, artifact.evidence["representation"], artifact.evidence["selected_conv_nodes"])
    quantized = copy.deepcopy(graph)
    second = next(node for node in quantized.graph.node if region + ".conv2.correction.1.weight" in node.input)
    original = second.input[0]
    second.input[0] = "test_correction_dequantized"
    quantized.graph.node.extend([
        onnx.helper.make_node("QuantizeLinear", [original, "test_scale"], ["test_correction_quantized"]),
        onnx.helper.make_node("DequantizeLinear", ["test_correction_quantized", "test_scale"], [second.input[0]]),
    ])
    with pytest.raises(BackendContractError, match="two factors in series"):
        verify_residual_onnx(quantized, artifact.evidence["representation"], artifact.evidence["selected_conv_nodes"])
    mutated = copy.deepcopy(graph)
    additive = next(node for node in mutated.graph.node if node.op_type == "Add" and "/conv2/" in node.name)
    additive.input[1] = additive.input[0]
    with pytest.raises(BackendContractError, match="explicit FP32 Add"):
        verify_residual_onnx(mutated, artifact.evidence["representation"], artifact.evidence["selected_conv_nodes"])
    bn = next(node for node in graph.graph.node if node.op_type == "BatchNormalization")
    skip_add = next(node for node in graph.graph.node if node.op_type == "Add" and bn.output[0] in node.input)
    skip_add.input[:] = [bn.output[0], bn.output[0]]
    with pytest.raises(BackendContractError, match="original block residual"):
        verify_residual_onnx(graph, artifact.evidence["representation"], artifact.evidence["selected_conv_nodes"])


def test_frozen_spectrum_reused_across_ranks_with_exact_cold_parity(inputs, monkeypatch):
    import fedcore.algorithm.low_rank.cv_execution as cv_execution
    model, calibration = inputs
    first, second = workflows(model, calibration, BlockRecipe(rank=8), BlockRecipe(rank=12))
    calls = []
    direct = cv_execution.frozen_conv2_spectrum

    def count(weight, keep):
        calls.append(tuple(keep))
        return direct(weight, keep)

    monkeypatch.setattr(cv_execution, "frozen_conv2_spectrum", count)
    store = StatisticsStore(2**20)
    assert isinstance(execute_float_workflow(model, calibration, first, frozen_statistics=store), CVWorkflowSuccess)
    cached = execute_float_workflow(model, calibration, second, frozen_statistics=store)
    cold = execute_float_workflow(model, calibration, second)
    assert len(calls) == 1 and len(store.refs) == 1
    ref, = store.refs
    extracted = store.read(ref, expected=ref.provenance)
    extracted.tensors[0].zero_()
    foreign = StatisticsStore(2**20)
    with pytest.raises(ArtifactStoreError, match="computed from the checked source"):
        foreign.put(ref.provenance, extracted)
    assert foreign.refs == () and foreign.used_bytes == 0
    with torch.no_grad():
        torch.testing.assert_close(cached.model(calibration), cold.model(calibration), rtol=0, atol=0)
    assert cached.evidence == cold.evidence
    stale = execute_float_workflow(model, calibration + 1, second, frozen_statistics=store)
    assert isinstance(stale, StructuralInvalid)
    changed = copy.deepcopy(model)
    with torch.no_grad():
        changed.layer1[0].conv2.weight[0, 0, 0, 0] += 1
    alternate, = workflows(changed, calibration, BlockRecipe(rank=8))
    assert isinstance(execute_float_workflow(changed, calibration, alternate, frozen_statistics=store), CVWorkflowSuccess)
    assert len(calls) == 2 and len(store.refs) == 2
    store.clear()
    assert store.used_bytes == 0


def test_frozen_spectrum_preflights_capacity_and_rolls_back_after_typed_failure(inputs, monkeypatch):
    import fedcore.algorithm.low_rank.cv_execution as cv_execution
    import fedcore.algorithm.heterogeneous.cv as cv
    model, calibration = inputs
    workflow, = workflows(model, calibration, BlockRecipe(rank=8, correction_rank=4))
    calls = []
    direct = cv_execution.frozen_conv2_spectrum

    def count(weight, keep):
        calls.append(tuple(keep))
        return direct(weight, keep)

    def reject(*args):
        raise ValueError("forced correction failure")

    monkeypatch.setattr(cv_execution, "frozen_conv2_spectrum", count)
    small = StatisticsStore(1)
    failure = execute_float_workflow(model, calibration, workflow, frozen_statistics=small)
    assert isinstance(failure, ResourceFailure) and not calls and small.used_bytes == 0
    store = StatisticsStore(2**20)
    monkeypatch.setattr(cv, "attach_conv2_correction", reject)
    failure = execute_float_workflow(model, calibration, workflow, frozen_statistics=store)
    assert isinstance(failure, NumericalFailure) and len(calls) == 1 and not store.refs and store.used_bytes == 0


def test_frozen_spectrum_cannot_be_relabelled_in_equal_size_coordinates():
    first = FrozenSpectrumKey("source", "graph", "layer1.0.conv2", "calibration", (0, 1), 64, "solver")
    other = replace(first, coordinates=(2, 3))
    tensors = tuple(torch.ones(shape, dtype=torch.float64) for shape in first.shapes)
    store = StatisticsStore(2**20)
    with store._transaction() as tx:
        tx.reserve(first, sum(value.numel() * value.element_size() for value in tensors))
        ref = tx.put(first, StatisticsSnapshot(tensors, (first.passport,), first.statistic))
    snapshot = store.read(ref, expected=first)
    with pytest.raises(ArtifactStoreError, match="exact passport"):
        with store._transaction() as tx:
            tx.put(other, snapshot)
    assert store.refs == (ref,)
