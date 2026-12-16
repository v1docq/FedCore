"""Low-rank (SVD-based) compression model wrapper.

This module defines :class:`LowRankModel`, a compression wrapper around
:class:`BaseNeuralModel` that:

* injects low-rank–specific hooks (see :data:`LRHooks`);
* trains the base model;
* decomposes supported layers in-place using SVD (or another decomposer);
* optionally composes weights for inference and loads decomposed checkpoints.
"""

from typing import Dict, Optional
from fedot.core.data.data import InputData
from fedot.core.operations.operation_parameters import OperationParameters
import torch_pruning as tp
import torch
from torch import nn
import inspect


from fedcore.algorithm.low_rank.rank_pruning import rank_threshold_pruning_in_place
from fedcore.algorithm.low_rank.svd_tools import load_svd_state_dict, decompose_module
from fedcore.architecture.computational.devices import default_device, extract_device
from fedcore.losses.low_rank_loss import HoyerLoss, OrthogonalLoss
from fedcore.models.network_impl.base_nn_model import BaseNeuralModel
from fedcore.models.network_impl.decomposed_layers import IDecomposed
from fedcore.repository.constant_repository import (
    DECOMPOSE_MODE,
    LRHooks
)
from fedcore.algorithm.base_compression_model import BaseCompressionModel
from tdecomp._base import Decomposer
from tdecomp.matrix.decomposer import DECOMPOSERS

from fedcore.api.utils.misc import trace_methods

def _get_all_decomposer_params():
    """Dynamically extract all unique parameters from all decomposer classes.

    Returns:
        set: Set of all parameter names across all decomposer implementations
    """
    all_params = set()
    for decomposer_cls in DECOMPOSERS.values():
        sig = inspect.signature(decomposer_cls.__init__)
        all_params.update(sig.parameters.keys())
    all_params.discard('self')
    return all_params


_DECOMPOSER_PARAMS = _get_all_decomposer_params()

# @trace_methods
class LowRankModel(BaseCompressionModel):
    """Compression model that applies low-rank (SVD-based) decomposition.

    The class wraps training of a base neural network and replaces eligible
    layers with low-rank decomposed counterparts. It also registers rank
    pruning hooks defined in :data:`LRHooks` and provides utilities for
    composing decomposed weights and loading decomposed checkpoints.

    Parameters
    ----------
    params : dict, optional
        Configuration dictionary. Common keys include:

        * ``decomposing_mode``: decomposition mode passed to
          :func:`decompose_module_in_place` (defaults to
          :data:`DECOMPOSE_MODE`).
        * ``decomposer``: name of the decomposer to use
          (e.g. ``"svd"``; default is ``"svd"``).
        * ``compose_mode``: compose mode passed to
          :func:`decompose_module_in_place` and
          :func:`load_svd_state_dict` (or ``None`` to use default).
        * Any additional keys supported by :class:`BaseCompressionModel`
          and :class:`BaseNeuralModel` (e.g. optimizer, scheduler, device).
    """
    _additional_hooks = [LRHooks]

    def __init__(self, params: Optional[OperationParameters] = {}):
        params = params or {}
        super().__init__(params)
        self.decomposing_mode = params.get("decomposing_mode", DECOMPOSE_MODE)
        self.decomposer = params.get('decomposer', 'svd')
        self.compose_mode = params.get("compose_mode", None)
        self.device = params.get("device", default_device())

        self.decomposer_params = self._extract_decomposer_params(params)

    def _extract_decomposer_params(self, params: OperationParameters) -> dict:
        """Extract decomposer parameters from operation parameters.

        Args:
            params: Operation parameters from config

        Returns:
            dict: Parameters for tdecomp decomposer (rank, distortion_factor, etc.)
        """
        params_dict = params.to_dict() if hasattr(params, 'to_dict') else dict(params)
        filtered_params = {
            key: value for key, value in params_dict.items()
            if key in _DECOMPOSER_PARAMS
        }

        if 'rank' not in filtered_params:
            filtered_params['rank'] = None

        if self.decomposer == 'svd':
            filtered_params.pop('power', None)
            filtered_params.pop('random_init', None)
        elif self.decomposer == 'two_sided':
            filtered_params.pop('power', None)
        elif self.decomposer == 'cur':
            filtered_params.pop('power', None)
            filtered_params.pop('random_init', None)

        return filtered_params

    def _get_example_input(self, input_data):
        """Override to handle tuples/lists with 2 or 3 elements (for LLM data),
        as well as dictionary inputs.

        Args:
            input_data: InputData or CompressionInputData with dataloader

        Returns:
            Tensor or structure that can be used as model input
        """
        batch = super()._get_example_input(input_data)

        if isinstance(batch, dict):
            return batch

        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            return batch[0]

        return batch

    # def _init_model(self, input_data):
    #     model = super()._init_model(input_data, self._additional_hooks)

    #     if self._model_id_before:
    #         self._registry.update_metrics(
    #             fedcore_id=self._fedcore_id,
    #             model_id=self._model_id_before,
    #             metrics={},
    #             stage="before",
    #             mode=self.__class__.__name__
    #         )


    #     decompose_module(
    #         model,
    #         self.decomposing_mode,
    #         self.decomposer,
    #         self.compose_mode,
    #         self.decomposer_params
    #     )
    #     model.to(self.device)

    #     self.model_after = model

    #     return self.model_after

    def _init_trainer_model_before_model_after_and_incapsulate_hooks(self, input_data):
        print('Prepare original model for Low Rank Truncation'.center(80, '='))

        super()._init_model_before_model_after(input_data)
        self.model_after = decompose_module(
            self.model_after,
            self.decomposing_mode,
            self.decomposer,
            self.compose_mode,
            self.decomposer_params
        )
        self.model_after.to(self.device)
        # if self._model_id_before: #TODO after big merge I don't know, do we need that "if". See PR "Model registry #33"
        #     self._registry.update_metrics(
        #         fedcore_id=self._fedcore_id,
        #         model_id=self._model_id_before,
        #         metrics={},
        #         stage="before",
        #         mode=self.__class__.__name__
        #     )

        from fedcore.algorithm.low_rank.hooks import OnetimeRankPruner
        super()._init_trainer_with_model_after(input_data, [])
        self.trainer.hooks.append(OnetimeRankPruner(self.trainer))


    def fit(self, input_data) -> None:
        """Train the model with low-rank–aware hooks and estimate compression.

        The method prepares the trainer and models, runs training, and then
        evaluates parameter statistics before and after decomposition.

        Parameters
        ----------
        input_data :
            Object required by the trainer to perform fitting
            (e.g. experimenter instance, dataloaders, or config).

        Returns
        -------
        nn.Module
            Trained and decomposed model instance (``self.model_after``) with
            ``_structure_changed__`` flag set to ``True``.
        """
        self._init_trainer_model_before_model_after_and_incapsulate_hooks(input_data)
        # base_params = self._estimate_params(self.model_before, example_batch)
        # self.trainer.model = self.model_after
        self.model_after = self.trainer.fit(input_data)

        if self._model_id_after:
            self._registry.update_metrics(
                fedcore_id=self._fedcore_id,
                model_id=self._model_id_after,
                metrics={},
                stage="after",
                mode=None,
                trainer=self.trainer
            )

        # self.compress(self.model_after)
        # check params
        example_batch = self._get_example_input(input_data)#.to(extract_device(self.model_before))
        self.estimate_params(example_batch, self.model_before, self.model_after)
        assert not self.model_before is self.model_after
        self.model_after._structure_changed__ = True
        return self.model_after

    # def compress(self, model: nn.Module):
    #     """Compose weights of all decomposed layers for inference.

    #     This helper iterates over all modules of the given ``model`` and,
    #     for each instance of :class:`IDecomposed`, calls
    #     :meth:`IDecomposed.compose_weight_for_inference` to materialize the
    #     effective weight matrix.

    #     Parameters
    #     ----------
    #     model : nn.Module
    #         Model whose decomposed layers should be switched to inference form.
    #     """
    #     for module in model.modules():
    #         if isinstance(module, IDecomposed):
    #             # module.inference_mode = True
    #             module.compose_weight_for_inference()

        # model_type = getattr(getattr(model, 'config', None), 'model_type', None)

        # if model_type in settings:
        #
        #     model_name = getattr(model.config, "name_or_path", None)
        #     if model_name is None:
        #         raise ValueError("Can't find model name in config to load tokenizer")

        #     tokenizer = AutoTokenizer.from_pretrained(model_name)
        #     trans_mla = TransMLA()
        #     model = trans_mla.reassemble(model, tokenizer=tokenizer)

        # if model_type in ['llama', 'mistral']:
        #
        #     model_name = getattr(model.config, "name_or_path", None)
        #     if model_name is None:
        #         raise ValueError("Can't find model name in config to load tokenizer")

        #     tokenizer = AutoTokenizer.from_pretrained(model_name)
        #     flat_llm = FlatLLM()
        #     model = flat_llm.reassemble(model, architecture=model_type, tokenizer=tokenizer)

    def prepare_candidate_catalog(self, model, calibration, **options):
        """Prepare bounded finite alternatives on a common frozen score context."""
        from fedcore.algorithm.low_rank.candidate_graph import prepare_candidate_catalog
        return prepare_candidate_catalog(model, calibration, **options)

    def compress_candidates(self, model, calibration, plan, *, store):
        """Replay a validated budget allocation and publish its independent model."""
        from fedcore.algorithm.low_rank.candidate_graph import apply_candidate_allocation
        result = apply_candidate_allocation(model, calibration, plan, store=store)
        self.model_before = model
        self.model_after = result.model
        self.transform_result = result
        trainer = getattr(self, 'trainer', None)
        if trainer is not None and getattr(trainer, 'model', None) is model:
            trainer.model = result.model
            trainer._fedcore_requires_optimizer_rebuild = True
        return result

    def plan_compression_graph(self, model, calibration, **options):
        """Prepare a metadata-only fixed weighted-SVD or ASVD workflow.

        This explicit G1 API reads capabilities and fingerprints only. It does
        not copy the model, install hooks, collect activations or solve SVD.
        """
        from fedcore.algorithm.low_rank.graph_execution import prepare_fixed_graph
        return prepare_fixed_graph(model, calibration, **options)

    def compress_graph(self, model, calibration, graph, *, store=None):
        """Execute a prepared fixed graph and return ``FixedGraphResult``.

        The result owns the independent model, validated metadata graph and
        numerical evidence. The default executes the whole existing recipe;
        staged_fixed_recipe_v1 executes canonical stages using the explicit
        bounded store. Runtime tensors and the store remain outside the plan.
        """
        from fedcore.algorithm.low_rank.graph_execution import execute_fixed_graph
        result = execute_fixed_graph(model, calibration, graph, store=store)
        self.model_before = model
        self.model_after = result.model
        self.transform_result = result
        trainer = getattr(self, 'trainer', None)
        if trainer is not None and getattr(trainer, 'model', None) is model:
            trainer.model = result.model
            trainer._fedcore_requires_optimizer_rebuild = True
        return result

    def prepare_compression_groups(self, model, calibration, requests, **options):
        """Read and check complete regions and a finite grouped schedule."""
        from .grouped_execution import prepare_grouped_workflow
        return prepare_grouped_workflow(model, calibration, requests, **options)

    def compress_groups(self, model, calibration, workflow, *, store):
        """Execute closed groups and publish their independent model on success."""
        from .grouped_execution import execute_grouped_workflow
        result = execute_grouped_workflow(model, calibration, workflow, store=store)
        self.model_before, self.model_after = model, result.model
        self.transform_result = result
        trainer = getattr(self, 'trainer', None)
        if trainer is not None and getattr(trainer, 'model', None) is model:
            trainer.model = result.model
            trainer._fedcore_requires_optimizer_rebuild = True
        return result

    def prepare_compression_grammar(self, model, calibration, **options):
        """Read and validate a finite recipe domain without running the model."""
        from .grammar_execution import prepare_grammar_space
        return prepare_grammar_space(model, calibration, **options)

    def compress_workflow(self, model, calibration, workflow):
        """Execute a checked grammar workflow and publish only successful work."""
        from .grammar_execution import WorkflowSuccess, execute_workflow
        result = execute_workflow(model, calibration, workflow)
        if type(result) is WorkflowSuccess:
            self.model_before, self.model_after = model, result.model
            self.transform_result = result
            trainer = getattr(self, 'trainer', None)
            if trainer is not None and getattr(trainer, 'model', None) is model:
                trainer.model = result.model
                trainer._fedcore_requires_optimizer_rebuild = True
        return result

    def prepare_compression_composition(self, model, request):
        """Check bounded ordered representation transitions and final storage."""
        from .compression_composition import prepare_composition
        return prepare_composition(model, request)

    def prepare_cv_grammar(self, model, calibration, **options):
        """Read the complete frozen CIFAR ResNet18 structural/SVD domain."""
        from .cv_execution import prepare_cv_grammar_space
        return prepare_cv_grammar_space(model, calibration, **options)

    def compress_cv_workflow(self, model, calibration, workflow):
        """Publish only an independent CV model with an exact checkpoint."""
        from .cv_execution import CVWorkflowSuccess, execute_cv_workflow
        result = execute_cv_workflow(model, calibration, workflow)
        if type(result) is CVWorkflowSuccess:
            self.model_before, self.model_after = model, result.model
            self.transform_result = result
            trainer = getattr(self, 'trainer', None)
            if trainer is not None and getattr(trainer, 'model', None) is model:
                trainer.model = result.model
                trainer._fedcore_requires_optimizer_rebuild = True
        return result

    def compress_composition(self, model, workflow):
        """Publish only an owned model with a verified reloadable checkpoint."""
        from .compression_composition import CompositionSuccess, execute_composition
        result = execute_composition(model, workflow)
        if type(result) is CompositionSuccess:
            self.model_before, self.model_after = model, result.model
            self.transform_result = result
            trainer = getattr(self, 'trainer', None)
            if trainer is not None and getattr(trainer, 'model', None) is model:
                trainer.model = result.model
                trainer._fedcore_requires_optimizer_rebuild = True
        return result

    def compress_weighted(self, model, calibration, **options):
        """Execute the explicit CPU weighted profile without implicit training.

        Existing fit and load_model signatures keep their historical behavior.
        The returned result contains an independent model, immutable plan and
        numerical evidence. Any trainer owning the input graph must rebuild
        its optimizer before further training.
        """
        from fedcore.algorithm.low_rank.execution import transform_weighted
        result = transform_weighted(model, calibration, **options)
        self.model_before = model
        self.model_after = result.model
        self.transform_result = result
        trainer = getattr(self, 'trainer', None)
        if trainer is not None and getattr(trainer, 'model', None) is model:
            trainer.model = result.model
            trainer._fedcore_requires_optimizer_rebuild = True
        return result

    def compress_profile(self, model, calibration, method_spec, **options):
        """Execute a named, versioned method with explicit data and resources."""
        from fedcore.algorithm.low_rank.method_execution import transform_method
        result = transform_method(model, calibration, method_spec, **options)
        self.model_before = model
        self.model_after = result.model
        self.transform_result = result
        trainer = getattr(self, 'trainer', None)
        if trainer is not None and getattr(trainer, 'model', None) is model:
            trainer.model = result.model
            trainer._fedcore_requires_optimizer_rebuild = True
        return result

    def build_architecture(self, architecture_spec, *, source=None, calibration=None, **options):
        """Construct/transfer a declared P5 graph; LRT needs no pretrained model."""
        from fedcore.algorithm.low_rank.architecture_profiles import build_architecture
        result = build_architecture(architecture_spec, source=source, calibration=calibration, **options)
        self.model_before = source
        self.model_after = result.model
        self.transform_result = result
        trainer = getattr(self, 'trainer', None)
        if source is not None and trainer is not None and getattr(trainer, 'model', None) is source:
            trainer.model = result.model
            trainer._fedcore_requires_optimizer_rebuild = True
        return result

    def load_model(self, model, state_dict_path: str) -> nn.Module:
        """Load a decomposed checkpoint and return the restored model, including a replaced root.

        The method uses :func:`load_svd_state_dict` to restore a state dict
        that already contains low-rank–decomposed parameters, and then moves
        the model to ``self.device``.

        Parameters
        ----------
        model : nn.Module
            Model instance into which the state dict will be loaded.
        state_dict_path : str
            Path to the serialized state dict file containing decomposed
            parameters.
        """
        restored = load_svd_state_dict(
            model=model,
            state_dict_path=state_dict_path,
            decomposing_mode=self.decomposing_mode,
            compose_mode=self.compose_mode,
            decomposer_params=self.decomposer_params,
        )
        restored.to(self.device)
        self.model_after = restored
        trainer = getattr(self, 'trainer', None)
        if trainer is not None and getattr(trainer, 'model', None) is model:
            trainer.model = restored
            # A pre-existing optimizer owns the old Parameters. The trainer must
            # rebuild it before continuing training with this restored graph.
            trainer._fedcore_requires_optimizer_rebuild = True
        return restored

    # def predict_for_fit(self, input_data, output_mode: str = 'fedcore'):
    #     """Return model after training."""
    #     return self.predict(input_data, output_mode)

    # def predict(self, input_data, output_mode: str = 'fedcore'):
    #     """Prediction using compressed model."""
    #     if output_mode == 'fedcore':
    #         self.trainer.model = self.model_after
    #     else:
    #         self.trainer.model = self.model_before
    #     return self.trainer.predict(input_data, output_mode)

    def predict_for_fit(self, input_data: InputData, output_mode: str = 'fedcore'):
        """Return the model object (before or after pruning) after `fit`.

        This helper is used in FedCore pipelines that expect a model object
        instead of predictions right after training.
        """
        return self.model_after if output_mode == 'fedcore' else self.model_before

    def predict(self, input_data: InputData, output_mode: str = 'fedcore'):
        """Run prediction using either the pruned or original model.

        Parameters
        ----------
        input_data : InputData
            Data for inference.
        output_mode : str, optional
            If ``"fedcore"`` (default), use the pruned model
            ``self.model_after``; otherwise use the original model
            ``self.model_before``.
        """
        if output_mode == 'fedcore':
            self.trainer.model = self.model_after
        else:
            self.trainer.model = self.model_before
        return self.trainer.predict(input_data, output_mode)
