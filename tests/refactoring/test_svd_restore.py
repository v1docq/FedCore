"""Real checkpoint round trips for each supported stored low-rank form."""
import copy
import gc
import io
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from fedcore.algorithm.low_rank.svd_tools import decompose_module, load_svd_state_dict
from fedcore.tools.registry.checkpoint_manager import CheckpointManager, CheckpointError


@pytest.mark.parametrize('mode', ['one_layer', 'two_layers', 'three_layers'])
@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('assembled', [False, True])
def test_actual_representation_roundtrip_after_cache_clear(tmp_path, mode, nested, assembled):
    dense = nn.Linear(5, 4).double().eval()
    source = nn.Sequential(copy.deepcopy(dense)) if nested else copy.deepcopy(dense)
    fitted = decompose_module(source, compose_mode=mode)
    layer = fitted[0] if nested else fitted
    if assembled:
        layer.compose_weight_for_inference()
    x = torch.randn(3, 5, dtype=torch.double)
    expected = dense(x).detach()
    path = tmp_path / 'svd.pt'
    torch.save(fitted.state_dict(), path)
    del fitted, source, layer
    gc.collect()
    template = nn.Sequential(nn.Linear(5, 4).double()) if nested else nn.Linear(5, 4).double()
    original = copy.deepcopy(template.state_dict())
    restored = load_svd_state_dict(template, True, path)
    torch.testing.assert_close(restored(x), expected, atol=1e-12, rtol=1e-12)
    actual = restored[0] if nested else restored
    assert actual._representation == (mode if assembled else 'three_layers')
    assert actual.representation_metadata()['version'] == 1
    for key, value in original.items():
        torch.testing.assert_close(template.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['one_layer', 'two_layers', 'three_layers'])
@pytest.mark.parametrize('profile', ['linear', 'grouped_conv', 'grouped_conv_spatial', 'grouped_conv1d', 'embedding'])
def test_manager_restores_allowlisted_profiles_from_real_file(tmp_path, mode, profile):
    if profile in ('grouped_conv', 'grouped_conv_spatial'):
        dense = nn.Conv2d(4, 6, (3, 2), groups=2, padding=(1, 1)).double()
        x = torch.randn(2, 4, 8, 7, dtype=torch.double)
    elif profile == 'grouped_conv1d':
        dense = nn.Conv1d(4, 6, 3, groups=2, padding=1).double()
        x = torch.randn(2, 4, 8, dtype=torch.double)
    elif profile == 'embedding':
        dense = nn.Embedding(9, 4, padding_idx=2).double()
        x = torch.tensor([0, 2, 7])
    else:
        dense = nn.Linear(5, 4).double()
        x = torch.randn(3, 5, dtype=torch.double)
    expected = dense(x).detach()
    fitted = decompose_module(dense, decomposing_mode='spatial' if profile == 'grouped_conv_spatial' else True,
                              compose_mode=mode)
    fitted.compose_weight_for_inference()
    fitted.eval()
    fitted.U.requires_grad_(False) if fitted.U is not None else fitted.weight.requires_grad_(False)
    manager = CheckpointManager(str(tmp_path), auto_cleanup=False)
    path = str(tmp_path / 'local.pt')
    manager.save_to_file(manager.serialize_to_bytes(fitted), path)
    del fitted
    gc.collect()
    restored = manager.load_from_file(path)
    torch.testing.assert_close(restored(x), expected, atol=1e-12, rtol=1e-12)
    assert restored._representation == mode and not restored.training
    assert not (restored.U if restored.U is not None else restored.weight).requires_grad


@pytest.mark.parametrize('representation', ['one_layer', 'two_layers', 'three_layers'])
def test_svd_restore_keeps_checkpoint_precision_in_float32_template(tmp_path, representation):
    dense = nn.Linear(3, 2, dtype=torch.float64)
    with torch.no_grad():
        dense.weight.copy_(torch.tensor([[2., -1., 0.5], [0.25, 1.5, 3.]], dtype=torch.float64))
        dense.bias.copy_(torch.tensor([1. + 2.**-40, -2. - 2.**-39], dtype=torch.float64))
    fitted = decompose_module(copy.deepcopy(dense), compose_mode=representation)
    fitted.compose_weight_for_inference()
    path = tmp_path / 'fp64-svd.pt'
    torch.save(fitted.state_dict(), path)
    template = nn.Linear(3, 2, dtype=torch.float32)
    template.bias.requires_grad_(False)
    before = copy.deepcopy(template.state_dict())

    restored = load_svd_state_dict(template, True, path)

    assert restored._representation == representation
    assert {parameter.dtype for parameter in restored.parameters()} == {torch.float64}
    assert {parameter.device for parameter in restored.parameters()} == {template.weight.device}
    assert not restored.bias.requires_grad
    assert torch.equal(restored.bias, dense.bias)
    x = torch.tensor([[0., 0., 0.], [1., 2., -3.]], dtype=torch.float64)
    torch.testing.assert_close(restored(x), dense(x), atol=1e-12, rtol=1e-12)
    for name, value in before.items():
        torch.testing.assert_close(template.state_dict()[name], value, atol=0, rtol=0)


def test_legacy_three_factor_checkpoint_remains_supported(tmp_path):
    dense = nn.Linear(5, 4).double()
    fitted = decompose_module(copy.deepcopy(dense))
    path = tmp_path / 'legacy.pt'
    torch.save(dict(fitted.state_dict()), path)
    restored = load_svd_state_dict(nn.Linear(5, 4).double(), True, path)
    x = torch.randn(3, 5, dtype=torch.double)
    torch.testing.assert_close(restored(x), dense(x))


@pytest.mark.parametrize('corruption', ['version', 'shape', 'missing', 'representation', 'mixed_bias_dtype', 'missing_mode'])
def test_invalid_last_node_does_not_mutate_template(tmp_path, corruption):
    fitted = decompose_module(nn.Sequential(nn.Linear(5, 4), nn.Linear(4, 3)))
    state = fitted.state_dict()
    if corruption == 'version':
        state._metadata['1']['fedcore_svd']['version'] = 999
    elif corruption == 'shape':
        state['1.Vh'] = torch.zeros(3, 99)
    elif corruption == 'missing':
        del state['1.Vh']
    elif corruption == 'mixed_bias_dtype':
        state['1.bias'] = state['1.bias'].double()
    elif corruption == 'missing_mode':
        del state._metadata['1']['fedcore_svd']['decomposing_mode']
    else:
        state._metadata['1']['fedcore_svd']['representation'] = 'one_layer'
    path = tmp_path / 'bad.pt'
    torch.save(state, path)
    template = nn.Sequential(nn.Linear(5, 4), nn.Linear(4, 3))
    modules = tuple(template.modules())
    before = copy.deepcopy(template.state_dict())
    with pytest.raises(ValueError):
        load_svd_state_dict(template, True, path)
    assert tuple(template.modules()) == modules
    assert not hasattr(template, '_fedcore_requires_optimizer_rebuild')
    for name, value in before.items():
        torch.testing.assert_close(template.state_dict()[name], value, rtol=0, atol=0)


def test_low_rank_owner_receives_restored_root(tmp_path):
    from fedcore.algorithm.low_rank.low_rank_opt import LowRankModel
    dense = nn.Linear(5, 4)
    fitted = decompose_module(copy.deepcopy(dense), compose_mode='two_layers')
    fitted.compose_weight_for_inference()
    path = tmp_path / 'root.pt'
    torch.save(fitted.state_dict(), path)
    owner = SimpleNamespace(decomposing_mode=True, compose_mode=None, decomposer_params={}, device='cpu',
                            trainer=SimpleNamespace(model=dense))
    LowRankModel.load_model(owner, dense, str(path))
    assert owner.model_after is owner.trainer.model and owner.model_after is not dense
    assert owner.trainer._fedcore_requires_optimizer_rebuild
    x = torch.randn(2, 5)
    torch.testing.assert_close(owner.model_after(x), fitted(x))


def test_lora_local_roundtrip_before_and_after_merge(tmp_path):
    from fedcore.models.network_modules.layers.lora import apply_lora
    source = apply_lora(nn.Linear(4, 3).double(), rank=2).eval()
    with torch.no_grad():
        source.lora_B['default'].weight.fill_(.2)
    x = torch.randn(3, 4, dtype=torch.double)
    manager = CheckpointManager(str(tmp_path), auto_cleanup=False)
    restored = manager.deserialize_from_bytes(manager.serialize_to_bytes(source))
    torch.testing.assert_close(restored(x), source(x), atol=1e-12, rtol=1e-12)
    restored.merge(); torch.testing.assert_close(restored(x), source(x), atol=1e-12, rtol=1e-12)
    replay = manager.deserialize_from_bytes(manager.serialize_to_bytes(restored))
    assert restored.merged and not replay.merged
    torch.testing.assert_close(replay(x), source(x), atol=1e-12, rtol=1e-12)
    restored.unmerge(); torch.testing.assert_close(restored(x), source(x), atol=1e-12, rtol=1e-12)


def test_merged_inactive_lora_cannot_be_replayed_as_active(tmp_path):
    from fedcore.models.network_modules.layers.lora import apply_lora
    layer = apply_lora(nn.Linear(4, 3), rank=2).eval()
    layer.update_layer("other", r=1)
    layer.merge(adapter_names=["other"])
    manager = CheckpointManager(str(tmp_path), auto_cleanup=False)
    with pytest.raises(CheckpointError, match="Unmerge"):
        manager.serialize_to_bytes(layer)
    assert layer.merged


def test_corrupt_manager_representation_rejects_without_mutation(tmp_path):
    manager = CheckpointManager(str(tmp_path), auto_cleanup=False)
    payload = torch.load(io.BytesIO(manager.serialize_to_bytes(decompose_module(nn.Linear(4, 3)))), weights_only=True)
    payload['architecture']['representation']['version'] = 99
    with pytest.raises(CheckpointError, match='version'):
        manager.restore(payload)


def test_checkpoint_manager_rejects_bias_with_incompatible_dtype(tmp_path):
    manager = CheckpointManager(str(tmp_path), auto_cleanup=False)
    layer = decompose_module(nn.Linear(4, 3, dtype=torch.float64))
    payload = torch.load(io.BytesIO(manager.serialize_to_bytes(layer)), weights_only=True)
    payload['state_dict']['bias'] = payload['state_dict']['bias'].float()
    with pytest.raises(CheckpointError, match='same dtype and device'):
        manager.restore(payload)


def test_legacy_solver_instance_and_rank_fraction_use_metadata_only_plan():
    from fedcore.algorithm.low_rank.decomposer import SVDDecomposition
    from fedcore.algorithm.low_rank.plans import TransformPlan
    instance = SVDDecomposition(rank=2)
    fitted = decompose_module(nn.Linear(5, 4), decomposer=instance)
    assert isinstance(fitted._fedcore_transform_plan, TransformPlan)
    assert isinstance(fitted._fedcore_transform_plan.request.solver, str)
    assert fitted.U.shape[-1] == fitted._fedcore_transform_plan.steps[0].rank == 2
    fraction = decompose_module(nn.Sequential(nn.Linear(6, 4), nn.Linear(4, 2)), decomposer_params={'rank': .5})
    assert [step.rank for step in fraction._fedcore_transform_plan.steps] == [2, 1]
    assert [fraction[index].U.shape[-1] for index in (0, 1)] == [2, 1]


def test_spatial_rank_larger_than_channel_rank_roundtrips_with_batchnorm(tmp_path):
    dense = nn.Sequential(nn.Conv2d(2, 2, 3), nn.BatchNorm2d(2)).eval()
    source = decompose_module(copy.deepcopy(dense).double(), 'spatial', decomposer_params={'rank': 3})
    weights = tmp_path / 'spatial.pt'
    torch.save(source.state_dict(), weights)
    data = torch.randn(4, 2, 5, 5, dtype=torch.float64)
    restored = load_svd_state_dict(dense, 'spatial', weights, decomposer_params={'rank': 3})
    assert restored[0].U.shape[-1] == 3
    assert restored[1].num_batches_tracked.dtype == torch.int64
    torch.testing.assert_close(restored(data), source(data))
    assert dense[1].weight.dtype == torch.float32


def test_checkpoint_splits_a_template_alias_and_preserves_frozen_composition(tmp_path):
    manager = CheckpointManager(tmp_path, auto_cleanup=False)
    dense = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    dense[1].load_state_dict(dense[0].state_dict())
    template = copy.deepcopy(dense)
    template[1].weight = template[0].weight
    independent = manager.deserialize_from_bytes(manager.serialize_to_bytes(dense), model=template)
    assert independent[0].weight is not independent[1].weight
    assert template[1].weight is template[0].weight
    dense[0].weight.requires_grad_(False)
    frozen = decompose_module(dense[0])
    restored = manager.deserialize_from_bytes(manager.serialize_to_bytes(frozen))
    restored.compose()
    assert not restored.weight.requires_grad


def test_petra_weighted_runner_rejects_resource_limit_before_copy():
    from fedcore.experiments.protocol import CandidateSpec
    from fedcore.experiments.runner import apply_candidate

    class CannotCopy(nn.Sequential):
        def __deepcopy__(self, _memo):
            pytest.fail('weighted runner copied the model before preflight')

    model = CannotCopy(nn.Linear(4, 4))
    bundle = SimpleNamespace(calibration=SimpleNamespace(x=torch.ones(2, 4)))
    protocol = SimpleNamespace(device="cpu", batch_size=1)
    candidate = CandidateSpec("weighted_svd", {"rank": 1, "max_peak_bytes": 64, "max_workspace_bytes": 32})
    with pytest.raises(ValueError, match="ResourceLimitExceeded"):
        apply_candidate(model, bundle, protocol, candidate)
