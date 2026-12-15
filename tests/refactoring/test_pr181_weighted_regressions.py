import pytest
import torch
from torch import nn

from fedcore.algorithm.low_rank.execution import WeightedProfileError, _patch_rows, transform_weighted
from fedcore.algorithm.low_rank.topology import TopologyError, replace_modules_atomically


class BufferedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(4, dtype=torch.float64), persistent=False)
        self.register_buffer("same_scale", self.scale)
        self.linear = nn.Linear(4, 4, bias=False, dtype=torch.float64)

    def forward(self, value):
        return self.linear(value * self.scale)


@pytest.mark.parametrize("fails", [False, True])
def test_weighted_transform_preserves_input_with_inplace_calibration(fails):
    class Model(nn.Sequential):
        def forward(self, value):
            result = super().forward(value)
            if fails:
                raise RuntimeError("model forward failed")
            return result

    data = torch.tensor([[-2., 1., -4., 3.], [1., -2., 3., -4.]], dtype=torch.float64)
    expected_data = data.clone()
    model = Model(nn.LeakyReLU(.5, inplace=True), nn.Linear(4, 4, dtype=torch.float64))
    if fails:
        with pytest.raises(RuntimeError, match="model forward failed"):
            transform_weighted(model, data, rank=1)
    else:
        fitted = transform_weighted(model, data, rank=1)
        reference = Model(nn.LeakyReLU(.5), nn.Linear(4, 4, dtype=torch.float64))
        reference.load_state_dict(model.state_dict())
        control = transform_weighted(reference, expected_data, rank=1)
        torch.testing.assert_close(fitted.model(expected_data.clone()), control.model(expected_data))
    torch.testing.assert_close(data, expected_data, rtol=0, atol=0)


def test_weighted_checkpoint_changes_with_nonpersistent_buffer_and_counts_shared_storage():
    model = BufferedModel()
    data = torch.arange(16, dtype=torch.float64).view(4, 4)
    first = transform_weighted(model, data, rank=1).evidence
    # Change only a nonpersistent buffer. Keep the separately registered persistent alias of the old value.
    model.scale = 2 * model.scale
    second = transform_weighted(model, data, rank=1).evidence
    assert first["checkpoint_id"] != second["checkpoint_id"]
    assert first["data_id"] == second["data_id"]
    assert first["tensor_bytes_before"] == (16 + 4) * 8
    assert second["tensor_bytes_before"] == (16 + 4 + 4) * 8
    assert first["parameters_before"] == 16


def test_linear_calibration_checks_copy_workspace_without_rejecting_views():
    linear = nn.Linear(4, 2)
    data = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
    noncontiguous = data.transpose(0, 1)
    with pytest.raises(WeightedProfileError, match="Linear.*workspace"):
        next(_patch_rows(linear, noncontiguous, workspace=95))
    (rows,) = next(_patch_rows(linear, noncontiguous, workspace=96))
    torch.testing.assert_close(rows, noncontiguous.contiguous().view(-1, 4))
    (view,) = next(_patch_rows(linear, data, workspace=1))
    assert view.untyped_storage()._cdata == data.untyped_storage()._cdata


def test_simultaneous_replacements_refuse_cycles_before_any_assignment():
    left = nn.Sequential(nn.Identity())
    right = nn.Sequential(nn.Identity())
    model = nn.Sequential(left, right)
    left_child, right_child = left[0], right[0]
    with pytest.raises(TopologyError, match="cycle"):
        replace_modules_atomically(model, {"0.0": right, "1.0": left})
    assert left[0] is left_child and right[0] is right_child
    assert not hasattr(model, "_fedcore_requires_optimizer_rebuild")


def test_weighted_workspace_reserves_batch_during_gram_accumulation():
    data = torch.arange(48 * 8, dtype=torch.float32).view(48, 8)
    model = nn.Sequential(nn.Linear(8, 8))
    # Each of the batch and three FP64 Gram matrices fits separately.
    with pytest.raises(WeightedProfileError, match="Gram accumulation"):
        transform_weighted(model, data, batch_size=48, rank=1, max_workspace_bytes=1536)
    bounded = transform_weighted(model, data, batch_size=48, rank=1, max_workspace_bytes=4096)
    full = transform_weighted(model, data, batch_size=48, rank=1)
    torch.testing.assert_close(bounded.model(data), full.model(data))
