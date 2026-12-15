"""Deployment and optimizer contracts after replacing or composing SVD factors."""
import pytest
import torch
from torch import nn

from fedcore.algorithm.low_rank.low_rank_opt import LowRankModel
from fedcore.algorithm.low_rank.rank_pruning import _apply_S_strategy
from fedcore.algorithm.low_rank.reassembly.core_reassemblers import ParentalReassembler
from fedcore.algorithm.low_rank.svd_tools import decompose_module, load_svd_state_dict
from tests.refactoring.test_core_contracts import dataset, isolated_registry


@pytest.mark.parametrize('representation', ['one_layer', 'two_layers', 'three_layers'])
@pytest.mark.parametrize('nested', [False, True])
def test_restore_inference_state_with_reduced_rank(representation, nested, tmp_path, isolated_registry):
    def factory():
        layer = nn.Linear(4, 3).double()
        return nn.Sequential(layer) if nested else layer

    source = decompose_module(factory(), compose_mode=representation)
    layer = source[0] if nested else source
    layer.set_U_S_Vh(layer.U[:, :2], layer.S[:2], layer.Vh[:2])
    layer.compose_weight_for_inference()
    path = tmp_path / 'state.pt'
    torch.save(source.state_dict(), path)
    operation = LowRankModel({'device': 'cpu'})
    restored = operation.load_model(factory(), path)
    assert restored is operation.model_after
    assert restored.state_dict().keys() == source.state_dict().keys()
    x = torch.eye(4, dtype=torch.double)
    torch.testing.assert_close(restored(x), source(x), rtol=0, atol=0)
    target = ParentalReassembler.reassemble(restored)
    standard = target[0] if nested else target
    assert type(standard) is nn.Linear and standard.weight is not layer.weight
    torch.testing.assert_close(target(x), source(x), rtol=1e-10, atol=1e-10)


def test_restored_grouped_convolution_uses_stored_rank(tmp_path):
    def factory():
        return nn.Conv2d(4, 6, 3, groups=2).double()

    source = decompose_module(factory(), 'spatial', compose_mode='two_layers')
    source.set_U_S_Vh(source.U[..., :1], source.S[..., :1], source.Vh[..., :1, :])
    source.compose_weight_for_inference()
    path = tmp_path / 'grouped.pt'
    torch.save(source.state_dict(), path)
    restored = load_svd_state_dict(factory(), 'spatial', path)
    x = torch.randn(2, 4, 5, 5, dtype=torch.double)
    torch.testing.assert_close(restored(x), source(x), rtol=0, atol=0)
    with pytest.raises(ValueError, match='dimensions'):
        load_svd_state_dict(factory(), 'channel', path)


@pytest.mark.parametrize('strategy', ['explained_variance', 'absolute_sum', 'energy'])
def test_full_threshold_keeps_every_nonzero_direction_before_rounding(strategy):
    spectrum = torch.tensor([1e-25, 1e30], dtype=torch.float32)
    assert _apply_S_strategy(spectrum, strategy, 1., 1).tolist() == [1, 0]


def test_weighted_rank_is_allocated_only_to_retained_directions():
    from fedcore.experiments.math_checks import weighted_svd
    weights = torch.diag(torch.tensor([1., 100.], dtype=torch.double))
    moment = torch.diag(torch.tensor([1., .01], dtype=torch.double))
    result = weighted_svd(weights, moment, 1, rcond=.02)
    expected = torch.diag(torch.tensor([1., 0.], dtype=torch.double))
    torch.testing.assert_close(result['approximation'], expected)
    assert result['moment_rank'] == result['actual_rank'] == 1
    assert result['weighted_error_squared'] == pytest.approx(100.)


def test_second_epoch_updates_composed_parameters(monkeypatch, isolated_registry):
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    op = LowRankModel({'device': 'cpu', 'epochs': 2, 'learning_rate': .01, 'rank_prune_each': 1,
                       'strategy': 'explained_variance', 'non_adaptive_threshold': .9,
                       'criterion': 'cross_entropy', 'log_each': 0, 'save_each': 0})
    updates = []
    step = torch.optim.Adam.step

    def observe(optimizer, *args, **kwargs):
        parameters = list(op.trainer.model.parameters())
        assert {id(p) for p in parameters} == {
            id(p) for group in optimizer.param_groups for p in group['params']}
        before = [p.detach().clone() for p in parameters]
        result = step(optimizer, *args, **kwargs)
        updates.append(any(not torch.equal(p, old) for p, old in zip(parameters, before)))
        return result

    monkeypatch.setattr(torch.optim.Adam, 'step', observe)
    op.fit(dataset(model, batch_size=20, shuffle=False))
    assert updates == [True, True]
