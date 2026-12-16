"""CPU quantization with independent baselines and observable QAT stages."""
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from typing import Optional
import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig,get_default_qat_qconfig,quantize_dynamic,QConfigMapping
from torch.ao.quantization.quantize_fx import prepare_fx,prepare_qat_fx,convert_fx
from fedcore.algorithm.base_compression_model import BaseCompressionModel


@dataclass(frozen=True)
class QuantizationResult:
    status:str
    mode:str
    model:Optional[nn.Module]=None
    reason:Optional[str]=None
    training_steps:int=0


class QuantizationError(RuntimeError):
    def __init__(self,result):
        self.result=result
        super().__init__(f'{result.status}: {result.reason}')


def validate_quantization_request(model,example,mode,backend,dtype):
    if mode not in ('dynamic','static','qat'):
        raise ValueError(f'Unsupported quantization mode: {mode}')
    if backend not in torch.backends.quantized.supported_engines or backend=='none':
        raise ValueError(f'Unsupported quantization backend: {backend}')
    if mode!='dynamic' and dtype!=torch.qint8:
        raise ValueError('Static quantization and QAT require qint8')
    if dtype not in (torch.qint8,torch.float16):
        raise ValueError('Quantization dtype must be qint8 or float16')
    if not isinstance(model,nn.Module):raise TypeError('Quantization requires nn.Module')
    if any(type(m).__module__.startswith(('torch.ao.nn.quantized','torch.nn.quantized')) for m in model.modules()):
        raise ValueError('Already quantized graphs cannot be composed with a float quantization node')
    if not isinstance(example,torch.Tensor) or example.is_quantized or not example.is_floating_point():
        raise ValueError('Quantization requires a floating tensor input')
    if mode=='dynamic' and not any(isinstance(m,(nn.Linear,nn.LSTM,nn.GRU,nn.RNN)) for m in model.modules()):
        raise ValueError('No supported dynamic quantization operation')


class BaseQuantizer(BaseCompressionModel):
    def __init__(self,params=None):
        params=params or {}
        super().__init__(params)
        self.quant_type=params.get('quant_type','dynamic')
        self.backend=params.get('backend','fbgemm')
        self.allow_conv = params.get('allow_conv', True)
        self.dtype=params.get('dtype',torch.qint8)
        self.device=torch.device('cpu')
        self.qat_params=dict(params.get('qat_params') or {})
        self.qconfig_mapping=params.get('qconfig_mapping')
        self.stage_ledger=params.get('stage_ledger')
        self.training_evidence={}
        self._completed_training_steps=0
        self.history={'train_loss':[],'val_loss':[]}
        self.quantization_result=QuantizationResult('not_started',self.quant_type)

    def _init_model(self,input_data):
        source=input_data.model
        loader = getattr(input_data, 'calibration_dataloader', None)
        if loader is None:
            loader = input_data.train_dataloader
        batches = iter(loader)
        try:
            batch = next(batches)
        except StopIteration as exc:
            raise ValueError('Quantization example loader is empty') from exc
        features = batch[0] if isinstance(batch, (tuple, list)) else batch
        self.data_batch_for_calib = features.detach().cpu()
        try:validate_quantization_request(source,self.data_batch_for_calib,self.quant_type,self.backend,self.dtype)
        except (ValueError,TypeError) as exc:
            self.quantization_result=QuantizationResult('not_applicable',self.quant_type,reason=str(exc))
            raise QuantizationError(self.quantization_result) from exc
        self.model_before=deepcopy(source)
        self.quant_model=deepcopy(source).cpu().eval()
        # Replay the example in its original stream, including for single-use iterators.
        if self.quant_type == 'qat' and loader is not input_data.train_dataloader:
            return input_data.train_dataloader
        return chain((batch,), batches)

    def _prepare_model(self, batches):
        if self.quant_type=='dynamic':return self.quant_model
        qconfig=(get_default_qat_qconfig(self.backend) if self.quant_type=='qat' else get_default_qconfig(self.backend))
        mapping=self.qconfig_mapping if self.qconfig_mapping is not None else QConfigMapping().set_global(qconfig)
        if not isinstance(mapping,QConfigMapping):raise ValueError('qconfig_mapping must be QConfigMapping')
        if not self.allow_conv:
            if self.qconfig_mapping is not None:
                mapping = deepcopy(mapping)
            for conv in (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.functional.conv1d,
                         nn.functional.conv2d, nn.functional.conv3d):
                mapping.set_object_type(conv, None)
        prepare=prepare_qat_fx if self.quant_type=='qat' else prepare_fx
        self.quant_model.train(self.quant_type=='qat')
        self.quant_model=prepare(self.quant_model,mapping,(self.data_batch_for_calib,))
        if self.quant_type=='static':
            with torch.no_grad():
                for batch in batches:self.quant_model(batch[0].cpu() if isinstance(batch,(tuple,list)) else batch.cpu())
        return self.quant_model

    def _train_qat(self, input_data, first_epoch):
        epochs=self.qat_params.get('epochs',2)
        if isinstance(epochs,bool) or not isinstance(epochs,int) or epochs<=0:raise ValueError('QAT requires at least one training epoch')
        optimizer_name=self.qat_params.get('optimizer','adam')
        optimizer_cls={'adam':torch.optim.Adam,'sgd':torch.optim.SGD}.get(optimizer_name)
        if optimizer_cls is None:raise ValueError(f'Unsupported QAT optimizer: {optimizer_name}')
        optimizer=optimizer_cls(self.quant_model.parameters(),lr=self.qat_params.get('lr',.001))
        criterion=self.qat_params.get('criterion','cross_entropy')
        if isinstance(criterion,str):
            criterion={'cross_entropy':nn.CrossEntropyLoss,'mse':nn.MSELoss}.get(criterion)
            if criterion is None:raise ValueError('Unsupported QAT criterion')
            criterion=criterion()
        steps=0
        max_steps=self.qat_params.get('max_steps')
        if max_steps is not None and (type(max_steps) is not int or max_steps<1):raise ValueError('Positive max_steps required')
        before={name:p.detach().clone() for name,p in self.quant_model.named_parameters() if p.requires_grad}
        self.quant_model.train()
        for epoch in range(epochs):
            batches = first_epoch if epoch == 0 else input_data.train_dataloader
            for features,target in batches:
                if max_steps is not None and steps>=max_steps:break
                if self.stage_ledger is not None:self.stage_ledger.checkpoint('qat_train',training_steps=1)
                optimizer.zero_grad()
                prediction, target = self.quant_model(features.cpu()), target.cpu()
                if isinstance(criterion, nn.MSELoss) and prediction.shape != target.shape:
                    raise ValueError('MSE prediction and target shapes must match')
                loss = criterion(prediction, target)
                if loss.ndim!=0 or not torch.isfinite(loss):raise ValueError('QAT requires a finite scalar training loss')
                loss.backward();optimizer.step();steps+=1
                self._completed_training_steps=steps
                if self.stage_ledger is not None:self.stage_ledger.complete_training_step('qat_train')
                self.training_evidence={'training_steps':steps,'changed_parameters':tuple(name for name,p in self.quant_model.named_parameters()
                    if name in before and not torch.equal(p.detach(),before[name])),
                    'parameter_delta_squared':sum(float((p.detach()-before[name]).double().square().sum())
                        for name,p in self.quant_model.named_parameters() if name in before)}
                self.history['train_loss'].append(float(loss.detach()))
            if max_steps is not None and steps>=max_steps:break
        if steps==0:raise ValueError('QAT training loader is empty')
        self.training_evidence={'training_steps':steps,'changed_parameters':tuple(name for name,p in self.quant_model.named_parameters()
            if name in before and not torch.equal(p.detach(),before[name])),
            'parameter_delta_squared':sum(float((p.detach()-before[name]).double().square().sum())
                for name,p in self.quant_model.named_parameters() if name in before)}
        return steps

    def fit(self,input_data):
        self._reset_fit_models()
        self.quant_model = None
        self._completed_training_steps = 0
        self.training_evidence = {}
        self.history = {'train_loss': [], 'val_loss': []}
        self.quantization_result = QuantizationResult('not_started', self.quant_type)
        engine=torch.backends.quantized.engine
        steps=0
        try:
            batches = self._init_model(input_data)
            torch.backends.quantized.engine=self.backend
            self._prepare_model(batches)
            if self.quant_type=='qat':steps=self._train_qat(input_data, batches)
            if self.quant_type=='dynamic':
                candidate=quantize_dynamic(nn.Sequential(self.quant_model),{nn.Linear,nn.LSTM,nn.GRU,nn.RNN},dtype=self.dtype,inplace=False)
            else:
                candidate=convert_fx(self.quant_model.eval())
            if not any(type(m).__module__.startswith(('torch.ao.nn.quantized','torch.nn.quantized')) for m in candidate.modules()):
                raise ValueError('Conversion produced no quantized operations')
            with torch.no_grad():candidate(self.data_batch_for_calib)
            self.quant_model=candidate
            self.model_after=candidate
            self.quantization_result=QuantizationResult('completed',self.quant_type,candidate,training_steps=steps)
            return candidate
        except QuantizationError:
            raise
        except Exception as exc:
            self.quantization_result=QuantizationResult('error',self.quant_type,reason=str(exc),training_steps=max(steps,self._completed_training_steps))
            raise QuantizationError(self.quantization_result) from exc
        finally:torch.backends.quantized.engine=engine

    def predict_for_fit(self,input_data,output_mode='fedcore'):
        if self.quantization_result.status!='completed':raise QuantizationError(self.quantization_result)
        return self.model_after if output_mode=='fedcore' else self.model_before

    predict=predict_for_fit
