"""Trusted local checkpoints with explicit architecture restoration.

PyTorch's weights-only loader is not a security boundary on supported Torch
2.2. Never use this module for files supplied through an untrusted service.
"""
import gc
import io
import os
from copy import deepcopy
from collections import OrderedDict
from collections.abc import Mapping
import torch
from torch import nn


class CheckpointError(ValueError):
    """Checkpoint metadata or weights do not satisfy the restoration contract."""


def _clone_state_value(value):
    """Copy only the types accepted by the weights-only serialization contract."""
    if isinstance(value, torch.Tensor):
        if value.is_quantized:
            result = {'__fedcore_state__': 'quantized_tensor', 'int_repr': value.int_repr().cpu(),
                      'qscheme': str(value.qscheme())}
            if value.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                result.update(scale=value.q_scale(), zero_point=value.q_zero_point())
            else:
                result.update(scales=value.q_per_channel_scales().cpu(),
                              zero_points=value.q_per_channel_zero_points().cpu(),
                              axis=value.q_per_channel_axis())
            return result
        return value.detach().cpu().clone()
    if isinstance(value, torch.dtype):
        return {'__fedcore_state__': 'dtype', 'name': str(value)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return type(value)(_clone_state_value(item) for item in value)
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise CheckpointError('State mappings require string keys')
        copied = OrderedDict() if isinstance(value, OrderedDict) else {}
        copied.update((key, _clone_state_value(item)) for key, item in value.items())
        if hasattr(value, '_metadata'):
            copied._metadata = _clone_state_value(value._metadata)
        return copied
    raise CheckpointError(f'Unsupported state value: {type(value).__name__}')


def _decode_state_value(value):
    if isinstance(value, Mapping):
        kind = value.get('__fedcore_state__')
        if kind == 'dtype':
            dtypes = {str(dtype): dtype for dtype in (torch.qint8, torch.quint8, torch.qint32,
                torch.float16, torch.float32, torch.float64, torch.int8, torch.uint8, torch.int32, torch.int64)}
            if value.get('name') not in dtypes:
                raise CheckpointError('Unsupported encoded dtype')
            return dtypes[value['name']]
        if kind == 'quantized_tensor':
            if value['qscheme'] in ('torch.per_tensor_affine', 'torch.per_tensor_symmetric'):
                return torch._make_per_tensor_quantized_tensor(value['int_repr'], value['scale'], value['zero_point'])
            if value['qscheme'] in ('torch.per_channel_affine', 'torch.per_channel_symmetric', 'torch.per_channel_affine_float_qparams'):
                return torch._make_per_channel_quantized_tensor(value['int_repr'], value['scales'], value['zero_points'], value['axis'])
            raise CheckpointError('Unsupported encoded quantization scheme')
        if kind is not None:
            raise CheckpointError('Unknown encoded state value')
        copied = OrderedDict() if isinstance(value, OrderedDict) else {}
        copied.update((key, _decode_state_value(item)) for key, item in value.items())
        if hasattr(value, '_metadata'):
            copied._metadata = _decode_state_value(value._metadata)
        return copied
    if isinstance(value, (tuple, list)):
        return type(value)(_decode_state_value(item) for item in value)
    return value


def _same_state_shape(actual, expected):
    if isinstance(expected, torch.Tensor):
        return isinstance(actual, torch.Tensor) and actual.shape == expected.shape
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and set(actual) == set(expected) and all(
            _same_state_shape(actual[key], expected[key]) for key in expected)
    if isinstance(expected, (tuple, list)):
        return type(actual) is type(expected) and len(actual) == len(expected) and all(
            _same_state_shape(a, b) for a, b in zip(actual, expected))
    return type(actual) is type(expected)


def describe_model(model):
    return _describe_model(model, {}, '')


def _buffer_paths(model):
    from fedcore.algorithm.low_rank.topology import module_paths
    return {f'{path}.{name}' if path else name: tensor
            for path, module in module_paths(model).items()
            for name, tensor in module._buffers.items()
            if tensor is not None and name not in module._non_persistent_buffers_set}


def _buffer_aliases(model):
    groups = {}
    for path, value in _buffer_paths(model).items():
        groups.setdefault(id(value), []).append(path)
    return tuple(tuple(group) for group in groups.values() if len(group)>1)


def _retie_buffers(model, groups):
    from fedcore.algorithm.low_rank.topology import module_paths
    paths, buffers = module_paths(model), _buffer_paths(model)
    for group in groups:
        source = buffers[group[0]]
        for path in group[1:]:
            owner, _, name = path.rpartition('.')
            paths[owner]._buffers[name] = source


def _same_buffer_values(left, right):
    if left.is_complex():
        left = torch.view_as_real(left.resolve_conj())
        right = torch.view_as_real(right.resolve_conj())
    if left.is_floating_point():
        return torch.allclose(left, right, rtol=0, atol=0, equal_nan=True)
    return torch.equal(left, right)


def _validate_tied_buffers(model, state):
    groups = _buffer_aliases(model)
    for group in groups:
        values = [state.get(path) for path in group]
        if any(not isinstance(value, torch.Tensor) for value in values) or any(
                value.shape!=values[0].shape or value.dtype!=values[0].dtype
                or not _same_buffer_values(value, values[0]) for value in values[1:]):
            raise CheckpointError('Conflicting state values for a shared buffer')
    return groups


def _describe_model(model, seen, path):
    """Only encode constructors from a fixed allowlist; never arbitrary Python."""
    if id(model) in seen:
        return {'type': 'ModuleAlias', 'target': seen[id(model)]}
    seen[id(model)] = path
    from fedcore.algorithm.low_rank.structured_layers import (FactorizedLinear,
        ResidualLinear, SharedBasisLinear, GroupedEmbedding, GroupedLMHead)
    structured = (FactorizedLinear, ResidualLinear, SharedBasisLinear, GroupedEmbedding, GroupedLMHead)
    if type(model) in structured:
        children = {}
        names = ('left', 'right') if type(model) is FactorizedLinear else (
            ('base', 'residual') if type(model) is ResidualLinear else (
            ('table',) if type(model) is GroupedLMHead else ()))
        for name in names:
            child_path = f'{path}.{name}' if path else name
            children[name] = _describe_model(getattr(model, name), seen, child_path)
            if children[name] is None:
                return None
        return {'type': type(model).__name__, 'config': model.representation_config(),
                'dtype': str(next(model.parameters()).dtype), 'children': children}
    from fedcore.models.network_impl.decomposed_layers import IDecomposed, DecomposableLayers
    from fedcore.models.network_modules.layers.lora import LoRALayer, Linear, Embedding, Conv2d
    if isinstance(model, IDecomposed):
        if type(model) not in DecomposableLayers.values():
            return None
        base_type = next((base for base in (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)
                          if isinstance(model, base)), None)
        if base_type is None:
            return None
        return {'type': type(model).__name__, 'base': _dense_description(model, base_type),
                'representation': model.representation_metadata(),
                'dtype': str(next(model.parameters()).dtype)}
    if isinstance(model, LoRALayer):
        if type(model) not in (LoRALayer, Linear, Embedding, Conv2d):
            return None
        # state_dict saves the unmerged base. Replaying only active adapters
        # cannot reproduce a disabled or inactive adapter folded into the base.
        if model.merged and (model.disable_adapters or not set(model.merged_adapters) <= set(model.active_adapters)):
            raise CheckpointError('Unmerge inactive LoRA adapters before saving a checkpoint')
        return {'type': 'LoRA', 'base': _describe_model(model.base_layer, seen, path + '.base_layer' if path else 'base_layer'),
                'adapters': [{'name': name, 'r': rank, 'alpha': model.lora_alpha[name],
                              'dropout': getattr(model.lora_dropout[name], 'p', 0.)} for name, rank in model.r.items()],
                'active': model.active_adapters, 'disabled': model.disable_adapters}
    if type(model) in (nn.quantized.Linear, nn.quantized.dynamic.Linear):
        return {'type': 'DynamicQuantizedLinear' if type(model) is nn.quantized.dynamic.Linear else 'QuantizedLinear',
                'args': {'in_features': model.in_features, 'out_features': model.out_features,
                         'bias_': model.bias() is not None, 'dtype': str(model.weight().dtype)}}
    if type(model) is nn.Linear:
        return {'type': 'Linear', 'args': {'in_features': model.in_features,
                'out_features': model.out_features, 'bias': model.bias is not None}}
    if type(model) in (nn.Conv1d, nn.Conv2d, nn.Embedding):
        return _dense_description(model, type(model))
    if type(model) is nn.Sequential:
        children = {name: _describe_model(child, seen, f'{path}.{name}' if path else name)
                    for name, child in model._modules.items() if child is not None}
        return {'type': 'Sequential', 'children': children} if all(children.values()) else None
    if type(model) in (nn.ReLU, nn.Identity, nn.Sigmoid, nn.Tanh, nn.Flatten, nn.Dropout):
        args = {}
        if type(model) is nn.ReLU:
            args = {'inplace': model.inplace}
        elif type(model) is nn.Flatten:
            args = {'start_dim': model.start_dim, 'end_dim': model.end_dim}
        elif type(model) is nn.Dropout:
            args = {'p': model.p, 'inplace': model.inplace}
        return {'type': type(model).__name__, 'args': args}
    return None


def _dense_description(model, base_type):
    if base_type is nn.Linear:
        args = {'in_features': model.in_features, 'out_features': model.out_features, 'bias': model.bias is not None}
    elif base_type in (nn.Conv1d, nn.Conv2d):
        args = {name: getattr(model, name) for name in ('in_channels', 'out_channels', 'kernel_size',
                'stride', 'padding', 'dilation', 'groups', 'padding_mode')}
        args['bias'] = model.bias is not None
    else:
        args = {name: getattr(model, name) for name in ('num_embeddings', 'embedding_dim', 'padding_idx',
                'max_norm', 'norm_type', 'scale_grad_by_freq', 'sparse')}
    return {'type': base_type.__name__, 'args': args}


def build_model(description):
    return _build_model(description, {}, '')


def _build_model(description, seen, path):
    if not isinstance(description, dict):
        raise CheckpointError('Architecture is missing: provide model= or model_factory=')
    if description.get('type') == 'ModuleAlias':
        if set(description) != {'type', 'target'} or description.get('target') not in seen:
            raise CheckpointError('Invalid or forward module alias reference')
        return seen[description['target']]
    if description.get('type') == 'Sequential':
        if not isinstance(description.get('children'), Mapping):
            raise CheckpointError('Sequential architecture requires named children')
        model = nn.Sequential()
        seen[path] = model
        for name, child in description['children'].items():
            if not isinstance(name, str) or not name or '.' in name:
                raise CheckpointError('Invalid child module name')
            model.add_module(name, _build_model(child, seen, f'{path}.{name}' if path else name))
        return model
    from fedcore.models.network_impl.decomposed_layers import DecomposableLayers
    decomposed = {cls.__name__: cls for cls in DecomposableLayers.values()}
    kind = description.get('type')
    structured_names = ('FactorizedLinear', 'ResidualLinear', 'SharedBasisLinear',
                        'GroupedEmbedding', 'GroupedLMHead')
    if kind in structured_names:
        from fedcore.algorithm.low_rank.structured_layers import (FactorizedLinear,
            ResidualLinear, SharedBasisLinear, GroupedEmbedding, GroupedLMHead)
        from fedcore.algorithm.low_rank.structured_profiles import FactorPair
        config, children = description.get('config'), description.get('children')
        if (not isinstance(config, dict) or config.get('layer_type') != kind
                or type(config.get('version')) is not int or config['version'] != 1
                or description.get('dtype') not in ('torch.float32', 'torch.float64')
                or not isinstance(children, dict)):
            raise CheckpointError('Invalid P2 representation descriptor')
        dtype = getattr(torch, description['dtype'][6:])
        def child(name):
            return _build_model(children.get(name), seen, f'{path}.{name}' if path else name)
        try:
            if kind == 'FactorizedLinear':
                model = FactorizedLinear(config['in_features'], config['out_features'],
                    config['rank'], config['bias'], dtype=dtype)
                seen[path] = model
                model.left, model.right = child('left'), child('right')
            elif kind == 'SharedBasisLinear':
                model = SharedBasisLinear(config['in_features'], config['out_features'],
                    config['rank'], config['bias'], dtype=dtype)
            elif kind == 'ResidualLinear':
                base = child('base')
                pair = FactorPair(torch.zeros(config['out_features'], config['residual_rank'], dtype=dtype),
                                  torch.zeros(config['residual_rank'], config['in_features'], dtype=dtype))
                model = ResidualLinear(base, pair, freeze_base=config['freeze_base'])
                seen[path] = model
                model.residual = child('residual')
            elif kind == 'GroupedEmbedding':
                model = GroupedEmbedding(config['num_embeddings'], config['embedding_dim'],
                    config['group_sizes'], config['ranks'], padding_idx=config['padding_idx'], dtype=dtype)
            else:
                table = child('table')
                if type(table) is not GroupedEmbedding:
                    raise ValueError('A grouped head requires its explicit grouped table')
                bias = torch.zeros(table.num_embeddings, dtype=dtype) if config['bias'] else None
                model = GroupedLMHead(table, bias)
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            raise CheckpointError(f'Invalid P2 representation: {error}') from error
        seen[path] = model
        return model
    if kind in decomposed:
        from fedcore.algorithm.low_rank.svd_tools import restore_svd_representation
        metadata = description.get('representation')
        if not isinstance(metadata, Mapping) or description.get('dtype') not in ('torch.float16', 'torch.bfloat16', 'torch.float32', 'torch.float64'):
            raise CheckpointError('Invalid decomposed layer descriptor')
        base = _build_model(description.get('base'), {}, '').to(dtype=getattr(torch, description['dtype'][6:]))
        model = decomposed[kind](base, decomposing_mode=False)
        if kind == 'DecomposedConv2d':
            model._spatial = metadata.get('decomposing_mode') == 'spatial'
        model.decomposing_mode = metadata.get('decomposing_mode')
        try:
            values = {name: torch.zeros(shape, dtype=base.weight.dtype) for name, shape in metadata['shapes'].items()}
            restore_svd_representation(model, values, metadata)
        except (TypeError, ValueError, KeyError, RuntimeError) as error:
            raise CheckpointError(f'Invalid decomposed representation: {error}') from error
        seen[path] = model
        return model
    if kind == 'LoRA':
        from fedcore.models.network_modules.layers.lora import Linear, Conv2d, Embedding
        base = _build_model(description.get('base'), seen, path + '.base_layer' if path else 'base_layer')
        mapping = {nn.Linear: Linear, nn.Conv2d: Conv2d, nn.Embedding: Embedding}
        adapters = description.get('adapters')
        if type(base) not in mapping or not isinstance(adapters, list) or not adapters:
            raise CheckpointError('Invalid LoRA architecture')
        try:
            first = adapters[0]
            model = mapping[type(base)](base, first['name'], r=first['r'], lora_alpha=first['alpha'], lora_dropout=first['dropout'])
            for adapter in adapters[1:]:
                model.update_layer(adapter['name'], adapter['r'], adapter['alpha'], adapter['dropout'])
            model.set_adapter(description['active'])
            model.enable_adapters(not description['disabled'])
        except (TypeError, ValueError, KeyError) as error:
            raise CheckpointError(f'Invalid LoRA arguments: {error}') from error
        seen[path] = model
        return model
    constructors = {name: getattr(nn, name) for name in
                    ('Linear', 'Conv1d', 'Conv2d', 'Embedding', 'ReLU', 'Identity', 'Sigmoid', 'Tanh', 'Flatten', 'Dropout')}
    constructors.update({'QuantizedLinear': nn.quantized.Linear,
                         'DynamicQuantizedLinear': nn.quantized.dynamic.Linear})
    constructor = constructors.get(description.get('type'))
    if constructor is None:
        raise CheckpointError(f'Unsupported architecture: {description.get("type")!r}')
    try:
        args = dict(description.get('args', {}))
        if description.get('type') in ('QuantizedLinear', 'DynamicQuantizedLinear'):
            dtypes = {'torch.qint8': torch.qint8, 'torch.float16': torch.float16}
            if args.get('dtype') not in dtypes:
                raise CheckpointError('Unsupported quantized dtype')
            args['dtype'] = dtypes[args['dtype']]
        model = constructor(**args)
        seen[path] = model
        return model
    except (TypeError, ValueError, RuntimeError) as error:
        raise CheckpointError(f'Invalid architecture arguments: {error}') from error


class CheckpointManager:
    FORMAT = 'fedcore.weights'
    VERSION = 1

    def __init__(self, base_dir, auto_cleanup=True):
        self.base_dir, self.auto_cleanup = base_dir, auto_cleanup

    def get_checkpoint_dir(self, fedcore_id):
        return os.path.join(self.base_dir, 'checkpoints', fedcore_id)

    def generate_checkpoint_path(self, fedcore_id, model_id, timestamp):
        directory = self.get_checkpoint_dir(fedcore_id)
        os.makedirs(directory, exist_ok=True)
        safe_id = model_id.replace('/', '_').replace(chr(92), '_')
        return os.path.join(directory, f'{safe_id}_{timestamp}.pt')

    def serialize_to_bytes(self, model=None, model_path=None):
        if model is None and model_path:
            # Validate existing files before adding a registry record.
            payload = torch.load(model_path, map_location='cpu', weights_only=True)
            self._validate_payload(payload)
        elif isinstance(model, nn.Module):
            from fedcore.algorithm.low_rank.topology import inspect_topology
            topology = inspect_topology(model)
            if topology.storage_aliases:
                raise CheckpointError('Shared storage views require a separate checkpoint profile')
            payload = {'format': self.FORMAT, 'version': self.VERSION,
                       'architecture': describe_model(model),
                       'topology': {'version': 1, 'module_aliases': topology.module_aliases,
                                    'parameter_aliases': topology.parameter_aliases,
                                    'buffer_aliases': _buffer_aliases(model)},
                       'state_dict': _clone_state_value(model.state_dict()),
                       'training': {name: child.training for name, child in model.named_modules()}}
            payload['requires_grad'] = {name: param.requires_grad for name, param in model.named_parameters()}
            evidence = getattr(model, '_fedcore_method_evidence', None)
            if evidence is not None:
                import json
                try:
                    payload['method_evidence'] = json.loads(json.dumps(evidence, allow_nan=False))
                except (TypeError, ValueError) as error:
                    raise CheckpointError('Method evidence must be finite JSON metadata') from error
        else:
            raise CheckpointError('A torch.nn.Module or valid weights checkpoint is required')
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()

    def save_to_file(self, checkpoint_bytes, target_path, cleanup_after_save=None):
        if checkpoint_bytes is None:
            raise CheckpointError('Checkpoint bytes are missing')
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        temporary = target_path + '.tmp'
        try:
            with open(temporary, 'wb') as stream:
                stream.write(checkpoint_bytes)
            os.replace(temporary, target_path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
        if self.auto_cleanup if cleanup_after_save is None else cleanup_after_save:
            self._cleanup_gpu_memory()

    @classmethod
    def _validate_payload(cls, payload):
        if not isinstance(payload, Mapping):
            raise CheckpointError('Expected a weights-only checkpoint mapping')
        if 'format' in payload or 'version' in payload:
            if (payload.get('format') != cls.FORMAT or
                    type(payload.get('version')) is not int or payload['version'] != cls.VERSION):
                raise CheckpointError('Unknown checkpoint format or version')
            state = payload.get('state_dict')
        else:
            state = payload.get('state_dict', payload)  # legacy weights require explicit model
        if not isinstance(state, Mapping):
            raise CheckpointError('state_dict must contain named state values')
        for name in ('training', 'requires_grad'):
            values = payload.get(name, {})
            if not isinstance(values, Mapping) or any(
                    not isinstance(key, str) or type(value) is not bool for key, value in values.items()):
                raise CheckpointError(f'{name} must map names to Boolean flags')
        _clone_state_value(state)  # Reject arbitrary custom extra-state objects.
        try:
            return _decode_state_value(state)
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            raise CheckpointError(f'Invalid encoded state: {error}') from error

    @classmethod
    def restore(cls, payload, device=None, model=None, model_factory=None):
        state = cls._validate_payload(payload)
        if model is not None and model_factory is not None:
            raise CheckpointError('Supply either model or model_factory, not both')
        if model is not None:
            if not isinstance(model, nn.Module):
                raise CheckpointError('The supplied model must be torch.nn.Module')
            from fedcore.algorithm.low_rank.topology import inspect_topology
            if inspect_topology(model).storage_aliases:
                raise CheckpointError('Checkpoint restoration does not support shared storage views anywhere in the model')
        candidate = deepcopy(model) if model is not None else (
            model_factory() if model_factory is not None else build_model(payload.get('architecture')))
        if not isinstance(candidate, nn.Module):
            raise CheckpointError('The architecture factory must return torch.nn.Module')
        from fedcore.algorithm.low_rank.topology import inspect_topology, module_paths, parameter_paths, TopologyError
        from fedcore.algorithm.low_rank.svd_tools import retie_parameters, validate_svd_parameter_types, validate_tied_state
        from fedcore.models.network_impl.decomposed_layers import IDecomposed
        graph = payload.get('topology') if 'format' in payload else None
        if 'format' in payload and 'topology' in payload:
            if not isinstance(graph, Mapping) or type(graph.get('version')) is not int or graph['version'] != 1:
                raise CheckpointError('Unknown checkpoint topology version')
            paths = module_paths(candidate)
            params = parameter_paths(candidate)
            for field, available in (('module_aliases', paths), ('parameter_aliases', params)):
                groups = graph.get(field)
                if not isinstance(groups, (list, tuple)) or any(
                    not isinstance(group, (list, tuple)) or len(group) < 2 or
                    any(not isinstance(path, str) or path not in available for path in group) or
                    len(set(group)) != len(group) for group in groups):
                    raise CheckpointError(f'Invalid checkpoint {field}')
                flattened = [path for group in groups for path in group]
                if len(flattened) != len(set(flattened)):
                    raise CheckpointError(f'Overlapping checkpoint {field}')
            for group in graph['module_aliases']:
                if '' in group or any(type(paths[path]) is not type(paths[group[0]]) for path in group):
                    raise CheckpointError('Incompatible checkpoint module aliases')
                source = paths[group[0]]
                for path in group[1:]:
                    owner, _, name = path.rpartition('.')
                    paths[owner]._modules[name] = source
                paths = module_paths(candidate)
            params = parameter_paths(candidate)
            trainable = payload.get('requires_grad', {})
            aliases = graph['parameter_aliases']
            for group in aliases:
                if any(path not in params or params[path].shape != params[group[0]].shape for path in group):
                    raise CheckpointError('Incompatible checkpoint parameter_aliases')
                first = state.get(group[0])
                if not isinstance(first, torch.Tensor) or any(
                        not isinstance(state.get(path), torch.Tensor) or state[path].dtype != first.dtype
                        or not torch.equal(state[path], first) for path in group[1:]):
                    raise CheckpointError(f'Conflicting checkpoint values for tied Parameters: {group}')
                if len({trainable[path] for path in group if path in trainable}) > 1:
                    raise CheckpointError('Conflicting requires_grad for tied Parameters')
            topology = inspect_topology(candidate)
            if set(map(frozenset, topology.module_aliases)) != set(map(frozenset, graph['module_aliases'])):
                raise CheckpointError('Checkpoint module aliases do not match the architecture')
            if topology.storage_aliases:
                raise CheckpointError('Checkpoint restoration does not support shared storage views')
        else:
            try:
                aliases = validate_tied_state(candidate, state).parameter_aliases
            except TopologyError as error:
                raise CheckpointError(str(error)) from error
        if graph is not None:
            groups = graph.get('buffer_aliases', _buffer_aliases(candidate))
            buffers = _buffer_paths(candidate)
            if (not isinstance(groups,(tuple,list)) or any(
                    not isinstance(group,(tuple,list)) or len(group)<2
                    or len(set(group))!=len(group) or any(path not in buffers for path in group)
                    for group in groups)):
                raise CheckpointError('Invalid checkpoint buffer aliases')
            flattened = [path for group in groups for path in group]
            if len(flattened)!=len(set(flattened)):
                raise CheckpointError('Overlapping checkpoint buffer aliases')
            for group in groups:
                source = buffers[group[0]]
                if any(buffers[path].shape!=source.shape or buffers[path].dtype!=source.dtype for path in group):
                    raise CheckpointError('Incompatible checkpoint buffer aliases')
            _retie_buffers(candidate,groups)
        buffer_ties = _validate_tied_buffers(candidate,state)
        expected = candidate.state_dict()
        if not _same_state_shape(state, expected):
            raise CheckpointError('Checkpoint keys or tensor shapes do not match the architecture')
        # assign retains each tensor dtype; restoration never mutates supplied models.
        try:
            for path, layer in candidate.named_modules():
                if isinstance(layer, IDecomposed):
                    prefix = f'{path}.' if path else ''
                    fields = ('weight', 'U', 'S', 'Vh', 'bias')
                    validate_svd_parameter_types(state[prefix + name] for name in fields if prefix + name in state)
            candidate.load_state_dict(state, strict=True, assign=True)
        except (RuntimeError, KeyError, TypeError, ValueError) as error:
            raise CheckpointError(f'Checkpoint weights are incompatible: {error}') from error
        candidate.to(device or 'cpu')
        # assign=True and device conversion may each replace Parameter objects.
        retie_parameters(candidate, aliases)
        if graph is not None:
            actual = inspect_topology(candidate).parameter_aliases
            if set(map(frozenset, actual)) != set(map(frozenset, aliases)):
                raise CheckpointError('Checkpoint parameter_aliases do not match the architecture')
        _retie_buffers(candidate,buffer_ties)
        training = payload.get('training', {})
        for name, child in candidate.named_modules(remove_duplicate=False):
            child.training = training.get(name, child.training)
        for name, param in candidate.named_parameters(remove_duplicate=False):
            param.requires_grad_(payload.get('requires_grad', {}).get(name, param.requires_grad))
        if 'method_evidence' in payload:
            import json
            try:
                candidate._fedcore_method_evidence = json.loads(json.dumps(payload['method_evidence'], allow_nan=False))
            except (TypeError, ValueError) as error:
                raise CheckpointError('Invalid finite method evidence') from error
        for layer in candidate.modules():
            if isinstance(layer, IDecomposed):
                layer._weight_requires_grad = any(
                    parameter.requires_grad for parameter in (layer.weight, layer.U, layer.S, layer.Vh)
                    if parameter is not None)
        return candidate

    def load_from_file(self, checkpoint_path, device=None, *, model=None, model_factory=None):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(checkpoint_path)
        return self.restore(torch.load(checkpoint_path, map_location=device or 'cpu', weights_only=True),
                            device, model, model_factory)

    def deserialize_from_bytes(self, checkpoint_bytes, device=None, *, model=None, model_factory=None):
        return self.restore(torch.load(io.BytesIO(checkpoint_bytes), map_location=device or 'cpu', weights_only=True),
                            device, model, model_factory)

    def get_gpu_memory_stats(self):
        allocated = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        reserved = torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
        return {'allocated_gb': allocated / 1024**3, 'reserved_gb': reserved / 1024**3,
                'allocated_mb': allocated / 1024**2, 'reserved_mb': reserved / 1024**2}

    def _cleanup_gpu_memory(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
