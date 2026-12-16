import io

import pytest
import torch
from torch import nn

from fedcore.algorithm.low_rank.coupled_layers import ReferenceAttention, ReferenceMLP
from fedcore.algorithm.low_rank.method_execution import plan_method, transform_method
from fedcore.algorithm.low_rank.projection_execution import (
    ProjectionProfileError, collect_espace_backward, export_laser_compact)
from fedcore.algorithm.low_rank.projection_layers import CTRFieldGraph, CTRLinearSum
from fedcore.algorithm.low_rank.projection_specs import CTRAFM, CTRMLPAFM, ESPACE
from fedcore.algorithm.low_rank.statistics import StatisticsPassport
from fedcore.tools.registry.checkpoint_manager import CheckpointManager, CheckpointError


class OppositeBranches(nn.Module):
    def __init__(self, clone):
        super().__init__()
        self.clone = clone
        self.hidden = nn.Linear(2, 2, bias=False)
        self.a = nn.Linear(2, 1, bias=False)
        self.b = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.hidden.weight.copy_(torch.eye(2))
            self.a.weight.copy_(torch.tensor([[1., 0.]]))
            self.b.weight.copy_(-self.a.weight)

    def forward(self, x):
        h = self.hidden(x)
        return self.a(h.clone() if self.clone else h) + self.b(h)


@pytest.mark.parametrize("clone", [False, True])
def test_espace_backward_measures_selected_edge_only(clone):
    examples = [(torch.tensor([[1., 0.]]), torch.ones(1, 1))]
    passport = StatisticsPassport("checkpoint", "graph", "before", "input", "data")
    stats = collect_espace_backward(OppositeBranches(clone), ("a", "b", "hidden"), examples,
                                    passport, ESPACE("nl_first_order_bound"))
    for name in ("a", "b"):
        torch.testing.assert_close(stats[name].matrix, torch.diag(torch.tensor([8., 0.], dtype=torch.double)))
    assert not stats["hidden"].matrix.count_nonzero()


def test_espace_backward_keeps_upstream_path_through_selected_layer():
    model = OppositeBranches(False)
    with torch.no_grad():
        model.b.weight.zero_()
    passport = StatisticsPassport("checkpoint", "graph", "before", "input", "data")
    examples = [(torch.tensor([[1., 0.]]), torch.zeros(1, 1))]
    stats = collect_espace_backward(model, ("a", "hidden"), examples, passport, ESPACE("nl_first_order_bound"))
    assert stats["hidden"].matrix[0, 0].item() == 8.


def test_ctr_mlp_streams_output_statistics_and_bounds_each_batch(monkeypatch):
    x = torch.linspace(-1., 1., 5000, dtype=torch.double)
    rows = torch.stack((x, x.square()), dim=1)
    model = nn.Sequential(nn.Linear(2, 64, dtype=torch.double))
    output = model(rows).detach()
    mean = output.mean(0)
    _, vectors = torch.linalg.eigh((output - mean).T @ (output - mean))
    p = vectors[:, -1:]
    expected = (output - mean) @ p @ p.T + mean
    linear = nn.functional.linear

    def bounded_linear(inputs, *args, **kwargs):
        assert len(inputs) <= 256, "allocated the full calibration output"
        return linear(inputs, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(nn.functional, "linear", bounded_linear)
        options = dict(rank=1, target_paths=("0",), max_workspace_bytes=1024**2)
        result = transform_method(model, rows, CTRMLPAFM(), batch_size=256, **options)
        with pytest.raises(ProjectionProfileError, match="ResourceLimitExceeded"):
            transform_method(model, rows, CTRMLPAFM(), batch_size=len(rows), **options)
    torch.testing.assert_close(result.model(rows), expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("scale", [1., 1e6])
def test_laser_export_checks_relative_rank(scale):
    model = nn.Sequential(nn.Linear(4, 4, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(scale * torch.diag(torch.tensor([2e-6, 1e-6, 0., 0.])))
    with pytest.raises(ProjectionProfileError, match="selected rank"):
        export_laser_compact(model, "0", 1)
    with torch.no_grad():
        model[0].weight[1, 1].zero_()
    compact, _ = export_laser_compact(model, "0", 1)
    torch.testing.assert_close(compact(torch.eye(4)), model(torch.eye(4)), atol=0., rtol=1e-6)


def _ctr(dtype):
    table = nn.Embedding(2, 2, dtype=dtype)
    with torch.no_grad():
        table.weight.copy_(torch.tensor([[1000001., 1.], [999999., -1.]], dtype=dtype))
    return CTRFieldGraph({"a": table}, CTRLinearSum({"a": 2}, 1, dtype=dtype))


def test_ctr_fields_reject_unsupported_recovery_before_execution():
    graph = _ctr(torch.float32)
    spec = CTRAFM((("a", 1),), updates=2)
    with pytest.raises(ProjectionProfileError, match="updates"):
        plan_method(graph, spec)
    with pytest.raises(ProjectionProfileError, match="updates"):
        transform_method(graph, None, spec)


@pytest.mark.parametrize("path", ["down_proj", "up_proj", "q_proj"])
def test_espace_nested_reference_projection_checkpoint(tmp_path, path):
    model = (ReferenceAttention(4, 2, 1, 2, dtype=torch.double) if path == "q_proj" else
             ReferenceMLP(4, 6, dtype=torch.double))
    x = torch.randn(3, 5, 4, dtype=torch.double)
    transformed = transform_method(model, x, ESPACE(), target_paths=(path,), rank=1).model
    manager = CheckpointManager(str(tmp_path), auto_cleanup=False)
    payload = torch.load(io.BytesIO(manager.serialize_to_bytes(transformed)), weights_only=True)
    restored = manager.restore(payload)
    torch.testing.assert_close(restored(x), transformed(x))
    payload["architecture"]["children"][path]["config"]["rank"] = 2
    with pytest.raises(CheckpointError):
        manager.restore(payload)


def test_ctr_embedding_checkpoint_with_and_without_template(tmp_path):
    graph = _ctr(torch.double)
    manager = CheckpointManager(str(tmp_path), auto_cleanup=False)
    payload = torch.load(io.BytesIO(manager.serialize_to_bytes(graph)), weights_only=True)
    for template in (graph, None):
        restored = manager.restore(payload, model=template)
        torch.testing.assert_close(restored.fields.a.weight, graph.fields.a.weight, rtol=0., atol=0.)


@pytest.mark.parametrize("rank", [1, 2])
def test_ctr_large_mean_checkpoint_and_corrupt_correction(tmp_path, rank):
    graph = transform_method(_ctr(torch.float32), None, CTRAFM((("a", rank),))).model
    manager = CheckpointManager(str(tmp_path), auto_cleanup=False)
    payload = torch.load(io.BytesIO(manager.serialize_to_bytes(graph)), weights_only=True)
    restored = manager.restore(payload)
    x = torch.tensor([[0], [1]])
    torch.testing.assert_close(restored(x), graph(x))
    payload["state_dict"]["fields.a.affine_correction"][0] += 2.
    with pytest.raises(CheckpointError, match="affine correction"):
        manager.restore(payload)
