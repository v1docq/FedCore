from typing import Optional

import torch
from fedot.core.data.data import InputData, OutputData
from fedot.core.operations.evaluation.evaluation_interfaces import EvaluationStrategy
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.dataset_types import DataTypesEnum
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from fedcore.architecture.computational.devices import default_device
from fedcore.api.utils.evaluation import predict_module
from fedcore.data.data import CompressionOutputData, CompressionInputData
from fedcore.repository.model_repository import (
    PRUNER_MODELS,
    QUANTIZATION_MODELS,
    DISTILATION_MODELS,
    LOW_RANK_MODELS,
    DETECTION_MODELS,
    TRAINING_MODELS,
    LORA_MODELS,
)

from fedcore.models.network_impl.utils.trainer_factory import create_trainer_from_input_data

class FedCoreStrategy(EvaluationStrategy):
    def _convert_to_output(
        self,
        prediction,
        predict_data: CompressionInputData,
        output_data_type: DataTypesEnum = DataTypesEnum.table,
    ) -> CompressionOutputData:
        output_data = CompressionOutputData(
            features=predict_data.features,
            train_dataloader=predict_data.train_dataloader,
            val_dataloader=predict_data.val_dataloader,
            task=predict_data.task,
            num_classes=predict_data.num_classes,
            model=prediction if isinstance(prediction, torch.nn.Module) else getattr(prediction, 'model', None),
            data_type=DataTypesEnum.image,
            supplementary_data=predict_data.supplementary_data,
        )
        output_data.predict = prediction.predict if isinstance(prediction, OutputData) else prediction
        output_data.target = getattr(prediction, 'target', getattr(predict_data, 'target', None))
        output_data.idx = getattr(prediction, 'idx', predict_data.idx)
        output_data.input_dim = getattr(predict_data, 'input_dim', None)
        output_data.test_dataloader = getattr(predict_data, 'test_dataloader', None)
        output_data.calibration_dataloader = getattr(predict_data, 'calibration_dataloader', None)
        return output_data

    def __init__(
        self, operation_type: str, params: Optional[OperationParameters] = None
    ):
        super().__init__(operation_type, params)
        self.operation_impl = self._convert_to_operation(operation_type)(
            self.params_for_fit
        )

    def fit(self, train_data: CompressionInputData):
        self.operation_impl.fit(train_data)
        return self.operation_impl

    def predict(
        self, trained_operation, predict_data: CompressionInputData, output_mode: str = "default"
    ) -> CompressionOutputData:
        if output_mode in ('raw', 'labels', 'probs'):
            model = trained_operation.predict_for_fit(predict_data, 'fedcore')
            prediction = predict_module(model, predict_data, output_mode=output_mode)
        elif output_mode in ('default', 'model_before', 'model_after', 'original'):
            return self.predict_for_fit(trained_operation, predict_data, output_mode)
        else:
            prediction = trained_operation.predict(predict_data, output_mode)
        return self._convert_to_output(prediction, predict_data)

    def predict_for_fit(
        self, trained_operation, predict_data: CompressionInputData, output_mode: str = "default"
    ) -> CompressionOutputData:
        # FEDOT requests default output for parents, including during prediction.
        mode = 'original' if output_mode in ('original', 'model_before') else 'fedcore'
        model = trained_operation.predict_for_fit(predict_data, mode)
        return self._convert_to_output(model, predict_data)


class FedcoreTrainingStrategy(FedCoreStrategy):
    _operations_by_types = TRAINING_MODELS

    def __init__(
        self, operation_type: str, params: Optional[OperationParameters] = None
    ):
        from functools import partial
        self.operation_impl = partial(
            create_trainer_from_input_data,
            params=params
        )

    def fit(self, train_data: CompressionInputData):
        self.operation_impl = self.operation_impl(train_data)
        self.trained_model = self.operation_impl.fit(train_data)
        return self.operation_impl

    def predict(
        self, trained_operation, predict_data: InputData, output_mode: str = "default"
    ) -> OutputData:
        prediction = trained_operation.predict(predict_data, output_mode)
        converted = self._convert_to_output(prediction, predict_data)
        return converted

    def predict_for_fit(
        self, trained_operation, predict_data: InputData, output_mode: str = "default"
    ) -> OutputData:
        prediction = trained_operation.predict_for_fit(predict_data, output_mode)
        converted = self._convert_to_output(prediction, predict_data)
        return converted


class FedcoreLowRankStrategy(FedCoreStrategy):
    _operations_by_types = LOW_RANK_MODELS


class FedcoreLoraStrategy(FedCoreStrategy):
    _operations_by_types = LORA_MODELS


class FedcorePruningStrategy(FedCoreStrategy):
    _operations_by_types = PRUNER_MODELS


class FedcoreQuantizationStrategy(FedCoreStrategy):
    _operations_by_types = QUANTIZATION_MODELS


class FedcoreDistilationStrategy(FedcoreQuantizationStrategy):
    _operations_by_types = DISTILATION_MODELS


class FedcoreDetectionStrategy(EvaluationStrategy):
    _operations_by_types = DETECTION_MODELS

    def __init__(
        self, operation_type: str, params: Optional[OperationParameters] = None
    ):
        super().__init__(operation_type, params)
        self.operation_impl = self._convert_to_operation(operation_type)(
            self.params_for_fit
        )

    def fit(self, train_data: InputData):
        if train_data.idx == 0:
            num_classes = len(train_data.features_names)
            in_features = (
                self.operation_impl.roi_heads.box_predictor.cls_score.in_features
            )
            self.operation_impl.roi_heads.box_predictor = FastRCNNPredictor(
                in_features, num_classes
            )
        self.operation_impl.to(default_device())
        self.operation_impl.train()
        target = [{"boxes": train_data.target[0], "labels": train_data.target[1]}]
        self.operation_impl(torch.unsqueeze(train_data.features, dim=0), target)
        return self.operation_impl

    def predict(
        self,
        trained_operation,
        predict_data: CompressionInputData,
        output_mode: str = "default",
    ) -> CompressionOutputData:
        trained_operation.eval()
        pred = trained_operation(torch.unsqueeze(predict_data.features, dim=0))
        prediction = [
            pred[0]["boxes"].cpu().detach().numpy(),
            pred[0]["labels"].cpu().detach().numpy(),
            pred[0]["scores"].cpu().detach().numpy(),
        ]
        converted = self._convert_to_output(prediction, predict_data)
        return converted

    def predict_for_fit(
        self,
        trained_operation,
        predict_data: CompressionInputData,
        output_mode: str = "default",
    ) -> CompressionOutputData:
        trained_operation.eval()
        pred = trained_operation(torch.unsqueeze(predict_data.features, dim=0))
        converted = self._convert_to_output(pred, predict_data)
        return converted

    def _convert_to_output(
        self,
        prediction,
        predict_data: CompressionInputData,
        output_data_type: DataTypesEnum,
    ) -> OutputData:
        output_data = CompressionOutputData(
            # idx=[1, 2],
            features=predict_data.features,
            # train_dataloader=predict_data.train_dataloader,
            # val_dataloader=predict_data.val_dataloader,
            predict=prediction,
            task=predict_data.task,
            # target=predict_data.target,
            data_type=output_data_type,
            supplementary_data=predict_data.supplementary_data,
        )
        return output_data
