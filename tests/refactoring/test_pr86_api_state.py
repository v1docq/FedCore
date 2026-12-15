"""Regression coverage for refits and paired compression pipeline inference."""
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fedot.core.pipelines.pipeline_builder import PipelineBuilder

from fedcore.api.api_configs import LoraTemplate, QuantizationTemplate
from fedcore.api.config_factory import ConfigFactory
from fedcore.api.main import FedCore
from fedcore.api.utils.evaluation import predict_modules
from fedcore.metrics.quality import MetricFactory
from fedcore.repository.initializer_industrial_models import FedcoreModels
from tests.refactoring.test_core_contracts import (
    LocalSolver, configuration, dataset, identity_model, isolated_registry,
)


def opposite_model():
    model = identity_model()
    with torch.no_grad():
        model.weight.neg_()
    return model


class MutatingSolver(LocalSolver):
    def fit(self, data):
        super().fit(data)
        if getattr(data, 'fail', False):
            raise RuntimeError('failed after replacing model')
        return self


@pytest.mark.parametrize('method', ['fit', 'fit_no_evo'])
def test_refit_publishes_matched_models_only_after_success(method, tmp_path):
    a, b = identity_model(), opposite_model()
    api = FedCore(configuration(a, tmp_path, solver=MutatingSolver()), dask_client=object())
    fit = getattr(api, method)
    previous = api.predict(dataset(a, shuffle=False), 'original').predict.clone()
    original_a = api.original_model
    fit(dataset(b))
    torch.testing.assert_close(original_a.weight, a.weight)
    torch.testing.assert_close(api.original_model.weight, b.weight)
    assert api.original_model is not b
    assert api.metric_dict is None and api.manager.predicted_labels is None
    data = dataset(b, shuffle=False)
    output = api.predict(data, 'original')
    torch.testing.assert_close(output.predict, previous.flip(-1))
    report = api.get_report(data)
    assert report.loc['MulticlassAccuracy__2', (0, 'original')] == 0
    original_b, compressed_b, solver = api.original_model, api.compressed_model, api.manager.solver
    failed = dataset(a)
    failed.fail = True
    with pytest.raises(RuntimeError, match='failed after'):
        fit(failed)
    assert api.original_model is original_b
    assert api.compressed_model is compressed_b
    assert api.manager.solver is solver
    assert api.metric_dict is report and api.manager.predicted_labels is output
    result = fit(dataset(a))
    torch.testing.assert_close(api.original_model.weight, a.weight)
    torch.testing.assert_close(api.compressed_model.weight, a.weight)
    torch.testing.assert_close(compressed_b.weight, b.weight)
    assert result is api.manager.solver
    assert api.metric_dict is None and api.manager.predicted_labels is None


@pytest.mark.parametrize('method', ['fit', 'fit_no_evo'])
def test_repeated_real_pipeline_retrains_on_new_input(method, tmp_path, isolated_registry):
    a, b = identity_model(), opposite_model()
    api = FedCore(configuration(a, tmp_path), dask_client=object())
    api.manager.learning_config.peft_strategy_params.epochs = 0
    kwargs = {}
    if method == 'fit':
        with FedcoreModels():
            kwargs['predefined_model'] = PipelineBuilder().add_node(
                'training_model', params={'device': 'cpu', 'epochs': 0, 'criterion': 'cross_entropy'}).build()
    fit = getattr(api, method)
    first, second = dataset(a), dataset(b)
    fit(first, **kwargs)
    original, compressed = api.original_model, api.compressed_model
    fit(second, **kwargs)
    torch.testing.assert_close(original.weight, a.weight)
    torch.testing.assert_close(compressed.weight, a.weight)
    torch.testing.assert_close(api.original_model.weight, b.weight)
    torch.testing.assert_close(api.compressed_model.weight, b.weight)


def classifier():
    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
    with torch.no_grad():
        weights = torch.eye(2).repeat(4, 1) * torch.arange(1, 5).repeat_interleave(2)[:, None]
        model[0].weight.copy_(weights)
        model[2].weight.copy_(weights.T)
        model[0].bias.zero_()
        model[2].bias.zero_()
    return model


@pytest.mark.parametrize('node, params', [
    ('quantization_model', {'quant_type': 'dynamic'}),
    ('lora_model', {'lora_r': 1, 'lora_target_modules': ['0']}),
    ('distilation_model', {}),
    ('low_rank_model', {'rank_prune_each': -1, 'strategy': 'explained_variance',
                        'non_adaptive_threshold': .9}),
    ('pruning_model', {'importance': 'magnitude', 'pruning_ratio': .5, 'prune_each': -1,
                       'pruning_iterations': 1}),
])
def test_pipeline_metric_uses_compressed_logits_and_paired_targets(
        node, params, tmp_path, isolated_registry):
    model = classifier()
    api = FedCore(configuration(model, tmp_path), dask_client=object())
    data = api._process_input_data(dataset(model))
    params = dict(params, device='cpu', epochs=1, criterion='cross_entropy', log_each=0, save_each=0)
    with FedcoreModels():
        pipeline = PipelineBuilder().add_node(node, params=params).build()
        fit_result = pipeline.fit(data)
        operation = pipeline.root_node.fitted_operation
        assert fit_result.model is fit_result.predict is operation.model_after
        operation.model_before = opposite_model()
        inputs, labels = data.train_dataloader.dataset.tensors
        data.val_dataloader = DataLoader(
            TensorDataset(inputs, labels, torch.arange(len(labels))), batch_size=6, shuffle=True,
            generator=torch.Generator().manual_seed(7))
        result = pipeline.predict(data, output_mode='raw')
        torch.testing.assert_close(result.target, labels[result.idx])
        with torch.no_grad():
            expected = operation.model_after(inputs[result.idx])
        torch.testing.assert_close(result.predict, expected)
        assert not operation.model_before(inputs).argmax(-1).eq(labels).any()
        assert expected.argmax(-1).eq(result.target).all()
        metric = MetricFactory.get_metric('MulticlassAccuracy__2')
        batches = list(data.val_dataloader)
        data.val_dataloader = iter(batches)
        with torch.no_grad():
            logits = torch.cat([operation.model_after(x) for x, _, _ in batches])
        target = torch.cat([y for _, y, _ in batches])
        expected_accuracy = logits.argmax(-1).eq(target).float().mean().item()
        assert metric.get_value(pipeline, data) == expected_accuracy
        assert next(data.val_dataloader, None) is None
        assert pipeline.predict(data, output_mode='model_before').predict is operation.model_before
        assert pipeline.predict(data, output_mode='model_after').predict is operation.model_after


def test_lora_to_quantization_keeps_trained_parent_and_data_sources(tmp_path, isolated_registry):
    model = nn.Sequential(identity_model(), identity_model())
    config = configuration(model, tmp_path)
    config.learning_config.peft_strategy_params = [
        ConfigFactory.from_template(LoraTemplate(epochs=1, rank=1, target_layers=['0']))(),
        ConfigFactory.from_template(QuantizationTemplate(quant_type='dynamic'))(),
    ]
    api = FedCore(config, dask_client=object())
    data = dataset(model)
    data.calibration_dataloader = [next(iter(data.train_dataloader))]
    data.test_dataloader = data.val_dataloader
    api.fit_no_evo(data)
    root = api.manager.solver.root_node
    parent = root.nodes_from[0].fitted_operation
    x = torch.eye(2)
    assert not torch.equal(parent.model_after(x), model(x))
    torch.testing.assert_close(root.fitted_operation.model_before(x), parent.model_after(x))
    with FedcoreModels():
        processed = api._process_input_data(data)
        passed = root.nodes_from[0].predict(processed)
        for name in ('train_dataloader', 'val_dataloader', 'test_dataloader', 'calibration_dataloader'):
            assert getattr(passed, name) is getattr(data, name)
        assert passed.model is parent.model_after
        assert MetricFactory.get_metric('MulticlassAccuracy__2').get_value(api.manager.solver, processed) == 1


@pytest.mark.parametrize('column', [False, True])
def test_binary_predictions_are_per_sample(column, tmp_path):
    model = nn.Identity()
    api = FedCore(configuration(model, tmp_path))
    data = dataset(model)
    logits = torch.tensor([-2., 2.])
    data.val_dataloader = [(logits[:, None] if column else logits, torch.tensor([0, 1]))]
    torch.testing.assert_close(api.predict(data, 'labels').predict, torch.tensor([0, 1]))
    torch.testing.assert_close(api.predict(data, 'probs').predict, logits.sigmoid())


def test_paired_evaluation_isolates_inplace_inputs():
    model = nn.Sequential(nn.LeakyReLU(.5, inplace=True), identity_model())
    other = nn.Sequential(nn.LeakyReLU(.25, inplace=True), identity_model())
    data = dataset(model)
    x = torch.tensor([[-2., 1.]])
    data.val_dataloader = [(x, torch.tensor([1]))]
    for models in ({'a': model, 'b': other}, {'b': other, 'a': model}):
        _, _, predictions = predict_modules(models, data)
        torch.testing.assert_close(predictions['a'], torch.tensor([[-1., 1.]]))
        torch.testing.assert_close(predictions['b'], torch.tensor([[-.5, 1.]]))
        torch.testing.assert_close(x, torch.tensor([[-2., 1.]]))
