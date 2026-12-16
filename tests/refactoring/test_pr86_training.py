"""Input ownership and operation state across compression attempts."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fedcore.algorithm.distillation.distilator import BaseDistilator
from fedcore.algorithm.low_rank.lora_operation import BaseLoRA
from fedcore.algorithm.quantization import quantizers
from fedcore.algorithm.quantization.quantizers import BaseQuantizer, QuantizationError
from tests.refactoring.test_core_contracts import isolated_registry


@pytest.fixture
def data(isolated_registry):
    return SimpleNamespace(model=nn.Sequential(nn.Linear(2, 2)),
                           train_dataloader=[(torch.eye(2), torch.tensor([0, 1]))])


@pytest.mark.parametrize('mode', ['static', 'qat'])
@pytest.mark.parametrize('allow_conv', [False, True])
def test_conv_policy_and_first_batch(mode, allow_conv, data, monkeypatch):
    x = torch.arange(8.).reshape(2, 1, 2, 2)
    batch = (x, torch.tensor([0, 1]))
    data.model = nn.Sequential(nn.Conv2d(1, 2, 1), nn.Flatten(), nn.Linear(8, 2))
    if mode == 'static':
        data.calibration_dataloader = iter([batch])
    else:
        data.train_dataloader = iter([batch])
    op = BaseQuantizer({'quant_type': mode, 'allow_conv': allow_conv, 'qat_params': {'epochs': 1}})
    observed = []
    prepare_name = 'prepare_qat_fx' if mode == 'qat' else 'prepare_fx'
    prepare = getattr(quantizers, prepare_name)
    convert = quantizers.convert_fx

    def observe(*args, **kwargs):
        graph = prepare(*args, **kwargs)
        graph.register_forward_pre_hook(lambda module, inputs: observed.append(inputs[0].clone()))
        return graph

    def verify(graph):
        assert len(observed) == 1
        torch.testing.assert_close(observed[0], x)
        return convert(graph)

    monkeypatch.setattr(quantizers, prepare_name, observe)
    monkeypatch.setattr(quantizers, 'convert_fx', verify)
    result = op.fit(data)
    assert op.quantization_result.training_steps == int(mode == 'qat')
    conv = torch.ao.nn.quantized.Conv2d if allow_conv else nn.Conv2d
    assert isinstance(result.get_submodule('0'), conv)
    assert isinstance(result.get_submodule('2'), torch.ao.nn.quantized.Linear)


def test_failed_quantizer_refit_invalidates_result(data):
    op = BaseQuantizer({'quant_type': 'qat', 'qat_params': {'epochs': 1}})
    op.fit(data)
    data.calibration_dataloader = iter([])
    with pytest.raises(QuantizationError, match='empty') as error:
        op.fit(data)
    assert error.value.result is op.quantization_result
    assert op.quantization_result.status == 'error'
    assert op.model_after is None and op.quantization_result.model is None
    assert op.history['train_loss'] == []
    with pytest.raises(QuantizationError):
        op.predict_for_fit(data)
    del data.calibration_dataloader
    assert op.fit(data) is op.predict(data)
    assert len(op.history['train_loss']) == 1


@pytest.mark.parametrize('operation', [BaseDistilator, BaseLoRA])
def test_no_training_result_without_steps_in_this_attempt(operation, data):
    op = operation({'device': 'cpu', 'epochs': 1})
    batches = data.train_dataloader
    for _ in range(2):
        data.train_dataloader = []
        with pytest.raises(ValueError, match='empty'):
            op.fit(data)
        assert op.history == []
        assert op.model_after is None
        data.train_dataloader = batches
        assert op.fit(data) is op.model_after
        assert len(op.history) == 1
