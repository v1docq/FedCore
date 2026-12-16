"""Verify that a serialized Conv2 correction is a real two-branch FP32 sum."""
from __future__ import annotations

from .contracts import BackendContractError
from fedcore.algorithm.pruning.sparse.cv_channels import BLOCK_OUTPUTS, BLOCK_PATHS, BLOCK_STRIDES


def verify_residual_onnx(graph, representation, selected):
    if type(representation) is not dict or type(representation.get("version")) is not int:
        raise BackendContractError("ResidualTopology", "Deployment needs an integer versioned representation")
    correction = representation.get("conv2_correction")
    if "conv2_correction" not in representation and representation.get("version") == 1:
        if any(any(fragment in weight.name for fragment in (".conv2.base.", ".conv2.correction."))
               for weight in graph.graph.initializer):
            raise BackendContractError("ResidualTopology", "Conv2 correction weights require a versioned declaration")
        return
    from onnx import TensorProto, helper

    if (representation.get("version") != 2 or type(correction) is not list or len(correction) != 2
            or correction[0] not in BLOCK_PATHS or type(correction[1]) is not int or correction[1] < 1):
        raise BackendContractError("ResidualTopology", "Invalid Conv2 correction representation")
    region, correction_rank = correction
    index = BLOCK_PATHS.index(region)
    width = BLOCK_OUTPUTS[index]
    ranks = representation.get("conv2_ranks")
    widths = representation.get("block_widths")
    channels = representation.get("channel_indices")
    if (any(type(values) is not list or len(values) != len(BLOCK_PATHS) for values in (ranks, widths, channels))
            or widths[index] != width or channels[index] != list(range(width))):
        raise BackendContractError("ResidualTopology", "Residual Conv2 needs the original complete input coordinates")
    base_rank = ranks[index]
    if type(base_rank) is not int or not 1 <= base_rank or (base_rank + correction_rank) * 10 >= 9 * width:
        raise BackendContractError("ResidualTopology", "Conv2 factor storage is outside the checked representation")
    nodes = tuple(graph.graph.node)
    producers = {output: node for node in nodes for output in node.output if output}
    weights = {weight.name: weight for weight in graph.graph.initializer}

    def reject(message):
        raise BackendContractError("ResidualTopology", message)

    def upstream(value):
        dequantize = producers.get(value)
        if dequantize is None or dequantize.op_type != "DequantizeLinear":
            return value
        quantize = producers.get(dequantize.input[0])
        if quantize is None or quantize.op_type != "QuantizeLinear" or tuple(quantize.input[1:]) != tuple(dequantize.input[1:]):
            reject("Conv2 activations must cross a matched Q/DQ pair")
        return quantize.input[0]

    def named_conv(path):
        quantized = path in selected
        matches = [node for node in nodes if node.op_type == "Conv" and len(node.input) >= 2 and
                   (node.name == selected[path] if quantized else node.input[1] == path + ".weight")]
        if len(matches) != 1:
            reject("Every correction block convolution must have one exact binding")
        return matches[0]

    def conv(path, shape):
        quantized = path in selected
        node = named_conv(path)
        if len(node.input) != 2:
            reject("Each residual factor requires one bias-free Conv")
        weight_name = node.input[1]
        if quantized:
            dequantize = producers.get(weight_name)
            if dequantize is None or dequantize.op_type != "DequantizeLinear":
                reject("Quantized residual base factors must dequantize their weights")
            weight_name = dequantize.input[0]
        weight = weights.get(weight_name)
        dtype = TensorProto.INT8 if quantized else TensorProto.FLOAT
        if weight is None or tuple(weight.dims) != shape or weight.data_type != dtype:
            reject("Physical residual factor weights must have the declared shape and dtype")
        attrs = {item.name: helper.get_attribute_value(item) for item in node.attribute}
        kernel = shape[-2:]
        pads = [1, 1, 1, 1] if kernel == (3, 3) else [0, 0, 0, 0]
        if (attrs.get("kernel_shape", list(kernel)) != list(kernel)
                or attrs.get("strides", [1, 1]) != [1, 1] or attrs.get("dilations", [1, 1]) != [1, 1]
                or attrs.get("pads", [0, 0, 0, 0]) != pads or attrs.get("group", 1) != 1
                or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"):
            reject("Residual factor convolution has different spatial coordinates")
        return node

    prefix = region + ".conv2."
    if any(path.startswith(prefix + "correction.") for path in selected):
        reject("Conv2 correction factors must stay in the FP32 branch")
    inputs, outputs = [], []
    for branch, rank in (("base", base_rank), ("correction", correction_rank)):
        first = conv(prefix + branch + ".0", (rank, width, 3, 3))
        second = conv(prefix + branch + ".1", (width, rank, 1, 1))
        factor_input = upstream(second.input[0]) if branch == "base" else second.input[0]
        if factor_input != first.output[0]:
            reject("Both branches must execute their two factors in series")
        inputs.append(first.input[0])
        outputs.append(second.output[0])
    if inputs[0] != inputs[1]:
        reject("Both residual branches must consume the same activation")
    conv1 = named_conv(region + ".conv1")
    activation = producers.get(upstream(inputs[0]))
    if activation is None or activation.op_type != "Relu" or upstream(activation.input[0]) != conv1.output[0]:
        reject("The shared activation must follow the first convolution of the corrected block")
    original_input = upstream(conv1.input[0])
    skip = original_input
    if BLOCK_STRIDES[index] != 1:
        downsample = named_conv(region + ".downsample.0")
        if upstream(downsample.input[0]) != original_input:
            reject("The block projection must consume the original block input")
        skip = downsample.output[0]
    sums = [node for node in nodes if node.op_type == "Add" and len(node.input) == 2
            and outputs[1] in node.input
            and {upstream(value) for value in node.input} == set(outputs)]
    if len(sums) != 1:
        reject("The two factor outputs must feed an explicit FP32 Add")
    bns = [node for node in nodes if node.op_type == "BatchNormalization" and node.input[0] == sums[0].output[0]]
    joins = [node for node in nodes if node.op_type == "Add" and len(node.input) == 2 and bns
             and bns[0].output[0] in node.input and {upstream(value) for value in node.input} == {bns[0].output[0], skip}]
    relus = [node for node in nodes if node.op_type == "Relu" and joins and node.input[0] == joins[0].output[0]]
    if len(bns) != 1 or len(joins) != 1 or len(relus) != 1:
        reject("One BatchNorm must follow the correction sum, before the original block residual")
    final_relu = relus[0].output[0]
    pending = [value.name for value in graph.graph.output]
    visited = set()
    while pending:
        value = pending.pop()
        if value == final_relu:
            return
        producer = producers.get(value)
        if producer is not None and value not in visited:
            visited.add(value)
            pending.extend(producer.input)
    reject("The corrected block must contribute to the exported model output")
