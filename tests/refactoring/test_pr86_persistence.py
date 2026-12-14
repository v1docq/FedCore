"""Registry and public checkpoint round trips on CPU."""
from copy import deepcopy
from io import BytesIO

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from fedot.core.repository.tasks import Task, TaskTypesEnum

from fedcore.algorithm.pruning.pruners import BasePruner
from fedcore.api.main import FedCore
from fedcore.data.data import CompressionInputData
from fedcore.tools.registry.checkpoint_manager import CheckpointError, CheckpointManager
from tests.refactoring.test_core_contracts import configuration, isolated_registry


def _pair(tied):
    left = nn.Linear(2, 2)
    right = deepcopy(left)
    if tied:
        right.weight = left.weight
    return nn.Sequential(left, right)


@pytest.mark.parametrize('tied', [True, False])
@pytest.mark.parametrize('route', ['auto', 'model', 'model_factory'])
def test_public_load_preserves_parameter_identity_and_flags(tmp_path, tied, route):
    source = _pair(tied).double().eval()
    source[0].weight.requires_grad_(False)
    source[1].bias.requires_grad_(False)
    source[1].train()
    api = FedCore(configuration(source, tmp_path))
    api.fedcore_model = source
    path = api.save('model')['model']
    template = _pair(not tied)
    original_template = deepcopy(template.state_dict())
    options = {'auto': {}, 'model': {'model': template},
               'model_factory': {'model_factory': lambda: _pair(not tied)}}
    restored = api.load(path, **options[route])
    assert (restored[0].weight is restored[1].weight) is tied
    assert (restored[0].weight.data_ptr() == restored[1].weight.data_ptr()) is tied
    assert [p.requires_grad for p in restored.parameters()] == [p.requires_grad for p in source.parameters()]
    assert [m.training for m in restored.modules()] == [False, False, True]
    inputs = torch.eye(2, dtype=torch.float64)
    torch.testing.assert_close(restored(inputs), source(inputs), rtol=0, atol=0)
    with torch.no_grad():
        restored[0].weight.add_(1)
    torch.testing.assert_close(restored[1].weight, source[1].weight + int(tied), rtol=0, atol=0)
    torch.testing.assert_close(template.state_dict(), original_template)
    assert (template[0].weight is template[1].weight) is not tied


def test_shared_module_and_independent_equal_module_round_trip(tmp_path):
    manager = CheckpointManager(str(tmp_path))
    layer = nn.Linear(2, 2)
    source = nn.Sequential(layer, deepcopy(layer), layer)
    restored = manager.deserialize_from_bytes(manager.serialize_to_bytes(source))
    assert restored[0] is restored[2] and restored[0] is not restored[1]
    torch.testing.assert_close(restored(torch.eye(2)), source(torch.eye(2)))


def test_conflicting_tied_weights_are_rejected(tmp_path):
    manager = CheckpointManager(str(tmp_path))
    payload = torch.load(BytesIO(manager.serialize_to_bytes(_pair(True))), weights_only=True)
    payload['state_dict']['1.weight'].add_(1)
    with pytest.raises(CheckpointError, match='[Cc]onflicting'):
        manager.restore(payload)


@pytest.mark.parametrize('change', [
    {'version': True},
    {'parameter_aliases': [('0.weight', 'missing.weight')]},
    {'parameter_aliases': [('0.weight', '0.weight')]},
    {'parameter_aliases': [('0.weight', '1.weight'), ('1.weight', '0.bias')]},
])
def test_invalid_topology_is_rejected_before_loading_weights(tmp_path, change):
    manager = CheckpointManager(str(tmp_path))
    payload = torch.load(BytesIO(manager.serialize_to_bytes(_pair(True))), weights_only=True)
    payload['topology'].update(change)
    template = _pair(False)
    before = deepcopy(template.state_dict())
    with pytest.raises(CheckpointError, match='topology|parameter_aliases'):
        manager.restore(payload, model_factory=lambda: template)
    torch.testing.assert_close(template.state_dict(), before)


def test_template_cannot_add_a_shared_module(tmp_path):
    manager = CheckpointManager(str(tmp_path))
    layer = nn.Linear(2, 2)
    with pytest.raises(CheckpointError, match='module aliases'):
        manager.deserialize_from_bytes(manager.serialize_to_bytes(_pair(False)),
                                       model=nn.Sequential(layer, layer))


def test_distinct_parameter_views_are_not_silently_split_or_tied(tmp_path):
    model = _pair(False)
    model[1].weight = nn.Parameter(model[0].weight.T)
    with pytest.raises(CheckpointError, match='storage views'):
        CheckpointManager(str(tmp_path)).serialize_to_bytes(model)


def test_legacy_checkpoint_without_topology_still_loads(tmp_path):
    manager = CheckpointManager(str(tmp_path))
    source = _pair(False)
    payload = torch.load(BytesIO(manager.serialize_to_bytes(source)), weights_only=True)
    payload.pop('topology', None)
    restored = manager.restore(payload)
    torch.testing.assert_close(restored.state_dict(), source.state_dict())
    assert restored[0].weight is not restored[1].weight


def test_pruning_cache_eviction_restores_fitted_shape_weights_and_output(isolated_registry):
    source = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    inputs = torch.arange(32).view(8, 4).float() / 32
    loader = DataLoader(TensorDataset(inputs, torch.arange(8) % 3), batch_size=4)
    data = CompressionInputData(model=source, train_dataloader=loader, val_dataloader=loader,
                                num_classes=3, input_dim=4, task=Task(TaskTypesEnum.classification))
    operation = BasePruner({'device': 'cpu', 'importance': 'magnitude', 'epochs': 1,
                            'prune_each': -1, 'pruning_ratio': .5, 'pruning_iterations': 1,
                            'criterion': 'cross_entropy', 'log_each': 0, 'save_each': 0})
    baseline = deepcopy(source)
    fitted = operation.fit(data)
    assert fitted[0].out_features == fitted[2].in_features == 4
    for _ in range(2):
        operation.clear_model_cache()
        for restored, expected, width in ((operation.model_after, fitted, 4),
                                          (operation.model_before, baseline, 8)):
            assert restored is not expected
            assert restored[0].out_features == restored[2].in_features == width
            torch.testing.assert_close(restored.state_dict(), expected.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(restored(inputs), expected(inputs), rtol=0, atol=0)
