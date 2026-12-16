"""Native LoRA must preserve aliases, padding rows and checkpoint predictions."""
import pytest
import torch
from torch import nn

from fedcore.api.api_configs import LoraTemplate
from fedcore.api.config_factory import ConfigFactory
from fedcore.api.main import FedCore
from fedcore.algorithm.low_rank.lora_operation import BaseLoRA
from fedcore.models.network_modules.layers.lora import Embedding, apply_lora
from tests.refactoring.test_core_contracts import configuration, dataset, isolated_registry


def test_merged_checkpoint_applies_the_shared_adapter_once_per_use(isolated_registry):
    def factory():
        layer = nn.Linear(1, 1, bias=False)
        return apply_lora(nn.Sequential(layer, layer), rank=1).eval()

    source = factory()
    assert source[0] is source[1]
    layer = source[0]
    with torch.no_grad():
        layer.base_layer.weight.fill_(1)
        layer.lora_A['default'].weight.fill_(1)
        layer.lora_B['default'].weight.fill_(1)
    x = torch.ones(1, 1)
    for merged in (False, True):
        if merged:
            layer.merge()
        torch.testing.assert_close(source(x), x * 4)
        manager = isolated_registry.checkpoint_manager
        checkpoint = manager.serialize_to_bytes(source)
        restored = manager.deserialize_from_bytes(checkpoint, model_factory=factory)
        assert restored[0] is restored[1]
        assert layer.merged is merged
        torch.testing.assert_close(restored(x), source(x))
        restored[0].merge()
        torch.testing.assert_close(restored(x), x * 4)
        restored.load_state_dict(source.state_dict())
        torch.testing.assert_close(restored(x), x * 4)


def test_embedding_padding_is_excluded_from_both_gradient_and_merged_weight():
    base = nn.Embedding(3, 2, padding_idx=1)
    with torch.no_grad():
        base.weight[1].fill_(3)
    adapter = Embedding(base, r=1)
    with torch.no_grad():
        adapter.lora_embedding_A['default'].fill_(1)
        adapter.lora_embedding_B['default'].fill_(1)
    padding = torch.tensor([1])
    output = adapter(padding)
    torch.testing.assert_close(output, base(padding))
    output.sum().backward()
    assert adapter.lora_embedding_B['default'].grad.count_nonzero() == 0
    adapter.eval().merge()
    torch.testing.assert_close(adapter(padding), base(padding))
    token = torch.tensor([2])
    torch.testing.assert_close(adapter(token), base(token) + 1)


def test_regression_template_uses_mse_and_sgd(tmp_path, isolated_registry, monkeypatch):
    model = nn.Sequential(nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        model[0].weight.zero_()
    config = configuration(model, tmp_path, problem='regression')
    config.learning_config.peft_strategy_params = ConfigFactory.from_template(
        LoraTemplate(epochs=1, rank=1, optimizer='sgd', criterion='mse'))()
    api = FedCore(config, dask_client=object())
    steps = []
    step = torch.optim.SGD.step

    def observe(optimizer, *args, **kwargs):
        steps.append(optimizer)
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.SGD, 'step', observe)
    data = dataset(model, problem='regression', batch_size=20, shuffle=False)
    api.fit_no_evo(data)
    operation = api.manager.solver.root_node.fitted_operation
    assert len(steps) == 1
    assert operation.history == pytest.approx([torch.arange(20.).square().mean().item()])
    assert operation.model_after[0].lora_B['default'].weight.count_nonzero() > 0


@pytest.mark.parametrize('key', ['optimizer', 'criterion'])
def test_unknown_training_configuration_fails_early(key):
    with pytest.raises(ValueError, match='Unsupported LoRA'):
        BaseLoRA({key: 'invalid'})
