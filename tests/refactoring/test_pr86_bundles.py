"""Shape, allocation and naming checks for the data-only model bundle."""
from collections import OrderedDict
import os

import pytest
import torch
from torch import nn

from fedcore.external_runtime.contracts import ContractError
from fedcore.external_runtime.models import build_model, load_model_bundle, model_descriptor, save_model_bundle
from fedcore.tools.export import ExportError, export_to_torchscript


@pytest.mark.parametrize('existing', [True, False])
@pytest.mark.parametrize('locked', ['model.pt', 'model.pt.json'])
def test_locked_destination_preserves_previous_export_pair(existing, locked, tmp_path, monkeypatch):
    path = tmp_path / 'model.pt'
    if existing:
        export_to_torchscript(nn.Linear(2, 1), path, torch.ones(1, 2))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    replace = os.replace
    attempts = []

    def deny(source, destination):
        if destination == tmp_path / locked:
            attempts.append(destination)
            raise PermissionError('file locked')
        replace(source, destination)

    monkeypatch.setattr(os, 'replace', deny)
    with pytest.raises(ExportError) as error:
        export_to_torchscript(nn.Linear(3, 1), path, torch.ones(1, 3))
    assert error.value.code == 'publication_failed'
    assert len(attempts) == 1
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize('named', [True, False])
def test_sequential_bundle_preserves_nested_paths_and_outputs(named, tmp_path):
    module = nn.Linear(4, 2)
    inner = nn.Sequential(OrderedDict(head=module)) if named else nn.Sequential(module)
    model = nn.Sequential(OrderedDict(block=inner)) if named else nn.Sequential(inner)
    restored = load_model_bundle(save_model_bundle(model, tmp_path / 'model.fcb'))
    assert list(restored.state_dict()) == list(model.state_dict())
    torch.testing.assert_close(restored(torch.eye(4)), model(torch.eye(4)))


@pytest.mark.parametrize('names', [['x', 'x'], ['a.b', 'c'], ['forward', 'b'], ['a'], ['a', 2]])
def test_bundle_rejects_malformed_names(names):
    descriptor = model_descriptor(nn.Sequential(nn.Identity(), nn.Identity()))
    with pytest.raises(ContractError):
        build_model(dict(descriptor, names=names))


@pytest.mark.parametrize('conv', [nn.Conv1d, nn.Conv2d])
@pytest.mark.parametrize('bias', [False, True])
def test_grouped_convolution_budget_is_exact(conv, bias):
    layer = conv(2048, 2048, 3, groups=2048, bias=bias)
    descriptor = model_descriptor(layer)
    size = sum(p.numel() * p.element_size() for p in layer.parameters())
    assert build_model(descriptor, max_bytes=size).weight.shape == layer.weight.shape
    with pytest.raises(ContractError, match='allocation'):
        build_model(descriptor, max_bytes=size - 1)
    descriptor['config']['groups'] = 1
    with pytest.raises(ContractError, match='allocation'):
        build_model(descriptor, max_bytes=size)
    descriptor['config']['groups'] = 0
    with pytest.raises(ContractError):
        build_model(descriptor)
