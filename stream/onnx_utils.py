import numpy as np
from onnx import AttributeProto, ModelProto, NodeProto, numpy_helper
from zigzag.parser.onnx.utils import get_onnx_tensor_type


def get_attribute_as_ints(
    node: NodeProto, attribute_name: str, default: list[int] | int | None = None
) -> list[int] | int:
    """! Return the value of an attribute of given name from the given attributes
    If name does not exist in attrs, the default provided by the caller is used.
    If the caller doesn't supply a default, an error is thrown.

    """
    attrs = node.attribute
    attrs_names = [attr.name for attr in attrs]
    try:
        name_idx = attrs_names.index(attribute_name)
        value = attrs[name_idx]
        attr_type = value.type
        if attr_type == AttributeProto.AttributeType.INT:  # type: ignore
            return int(value.i)
        elif attr_type == AttributeProto.AttributeType.INTS:  # type: ignore
            return list(value.ints)
        elif attr_type == AttributeProto.AttributeType.TENSOR:  # type: ignore
            return list(numpy_helper.to_array(value.t).tolist())  # type: ignore
        else:
            raise NotImplementedError(f"Attribute extraction of type {attr_type} not supported.")
    except ValueError as exc:
        if default is not None:
            return default
        else:
            raise ValueError(
                f"Node {node.name} has no attribute called {attribute_name} and no default. Attributes = {attrs_names}."
            ) from exc


def get_onnx_input_shapes(node: NodeProto, onnx_model: ModelProto) -> list[tuple[int, ...]]:
    """Return the shape of each input operand"""
    input_names = node.input
    input_shapes = [get_onnx_tensor_shape(name, onnx_model) for name in input_names]
    return input_shapes


def get_onnx_output_shapes(node: NodeProto, onnx_model: ModelProto) -> list[tuple[int, ...]]:
    """Return the shape of each output operand"""

    output_names = node.output
    output_shapes = [get_onnx_tensor_shape(name, onnx_model) for name in output_names]
    return output_shapes


def get_onnx_tensor_shape(tensor_name: str, onnx_model: ModelProto) -> tuple[int, ...]:
    shape = tuple(get_onnx_tensor_type(tensor_name, onnx_model).shape)
    if 0 not in shape:
        return shape

    inferred_shape = infer_tensor_shape(onnx_model, tensor_name)
    if inferred_shape is not None:
        return inferred_shape

    return shape


def infer_tensor_shape(onnx_model: ModelProto, tensor_name: str) -> tuple[int, ...] | None:
    producer = next((node for node in onnx_model.graph.node if tensor_name in node.output), None)
    if producer is None:
        return None

    if producer.op_type in (
        "Cast",
        "Clip",
        "Erf",
        "Exp",
        "Identity",
        "LayerNormalization",
        "Relu",
        "Sigmoid",
        "Sqrt",
        "Reciprocal",
    ):
        return get_onnx_tensor_shape(producer.input[0], onnx_model)

    if producer.op_type == "Slice":
        input_shape = get_onnx_tensor_shape(producer.input[0], onnx_model)
        starts, ends, axes, steps = get_slice_attributes(producer, onnx_model)
        output_shape = list(input_shape)
        for start, end, axis, step in zip(starts, ends, axes, steps, strict=True):
            axis = axis + len(input_shape) if axis < 0 else axis
            dim = input_shape[axis]
            if step > 0:
                start = min(max(start + dim if start < 0 else start, 0), dim)
                end = min(max(end + dim if end < 0 else end, 0), dim)
            else:
                start = min(max(start + dim if start < 0 else start, -1), dim - 1)
                end = min(max(end + dim if end < 0 else end, -1), dim - 1)
            output_shape[axis] = len(range(start, end, step))
        return tuple(output_shape)

    if producer.op_type == "ConstantOfShape":
        output_shape = evaluate_constant_tensor(onnx_model, producer.input[0])
        if output_shape is None:
            return None
        return tuple(int(dim) for dim in output_shape.flatten())

    if producer.op_type == "Gather":
        data_shape = get_onnx_tensor_shape(producer.input[0], onnx_model)
        indices = get_constant_tensor_array(onnx_model, producer.input[1])
        if indices is None:
            return None
        axis = get_axis_attribute(producer)
        axis = axis + len(data_shape) if axis < 0 else axis
        return data_shape[:axis] + tuple(indices.shape) + data_shape[axis + 1 :]

    if producer.op_type == "Reshape":
        input_shape = get_onnx_tensor_shape(producer.input[0], onnx_model)
        target_shape = get_constant_tensor_int(onnx_model, producer.input[1])
        allow_zero = get_attribute_as_ints(producer, "allowzero", default=0)
        resolved_shape = []
        inferred_dim_idx = None
        known_size = 1
        input_size = int(np.prod(input_shape))

        for idx, dim in enumerate(target_shape):
            if dim == 0 and not allow_zero:
                dim = input_shape[idx]
            if dim == -1:
                inferred_dim_idx = idx
                resolved_shape.append(dim)
            else:
                known_size *= dim
                resolved_shape.append(dim)

        if inferred_dim_idx is not None and known_size != 0:
            resolved_shape[inferred_dim_idx] = input_size // known_size

        return tuple(resolved_shape)

    if producer.op_type == "Transpose":
        input_shape = get_onnx_tensor_shape(producer.input[0], onnx_model)
        perm = get_attribute_as_ints(producer, "perm", default=list(reversed(range(len(input_shape)))))
        assert isinstance(perm, list)
        return tuple(input_shape[i] for i in perm)

    if producer.op_type == "Unsqueeze":
        input_shape = list(get_onnx_tensor_shape(producer.input[0], onnx_model))
        axes = get_constant_tensor_int(onnx_model, producer.input[1])
        output_rank = len(input_shape) + len(axes)
        for axis in sorted(axis + output_rank if axis < 0 else axis for axis in axes):
            input_shape.insert(axis, 1)
        return tuple(input_shape)

    if producer.op_type in ("Add", "Div", "GreaterOrEqual", "Mul", "Pow", "Sub", "Where"):
        input_shapes = [get_onnx_tensor_shape(input_name, onnx_model) for input_name in producer.input]
        if not input_shapes:
            return None
        return tuple(np.broadcast_shapes(*input_shapes))

    if producer.op_type == "Concat":
        axis = get_axis_attribute(producer)
        input_shapes = [get_onnx_tensor_shape(input_name, onnx_model) for input_name in producer.input]
        if not input_shapes:
            return None
        output_shape = list(input_shapes[0])
        output_shape[axis] = sum(shape[axis] for shape in input_shapes)
        return tuple(output_shape)

    if producer.op_type == "Conv":
        input_shape = get_onnx_tensor_shape(producer.input[0], onnx_model)
        weight_shape = get_onnx_tensor_shape(producer.input[1], onnx_model)
        spatial_rank = len(input_shape) - 2
        kernel_shape = get_attribute_as_ints(producer, "kernel_shape", default=list(weight_shape[2:]))
        strides = get_attribute_as_ints(producer, "strides", default=[1] * spatial_rank)
        dilations = get_attribute_as_ints(producer, "dilations", default=[1] * spatial_rank)
        pads = get_attribute_as_ints(producer, "pads", default=[0] * (2 * spatial_rank))
        assert isinstance(kernel_shape, list)
        assert isinstance(strides, list)
        assert isinstance(dilations, list)
        assert isinstance(pads, list)

        output_spatial = []
        for idx, input_dim in enumerate(input_shape[2:]):
            effective_kernel = dilations[idx] * (kernel_shape[idx] - 1) + 1
            padded_input = input_dim + pads[idx] + pads[idx + spatial_rank]
            output_spatial.append((padded_input - effective_kernel) // strides[idx] + 1)
        return (input_shape[0], weight_shape[0], *output_spatial)

    return None


def has_asymmetric_input_data(node: NodeProto, onnx_model: ModelProto):
    """Return true iff the node has two inputs and the input nodes have a different shape"""
    EXPECTED_INPUT_LENGTH = 2
    if len(node.input) != EXPECTED_INPUT_LENGTH:
        return False

    input_shape1, input_shape2 = get_onnx_input_shapes(node, onnx_model)
    return input_shape1 != input_shape2


def get_constant_tensor_int(onnx_model: ModelProto, constant_output_name: str):
    """In some cases, the constants to a node (e.g. slice and split indices) are saved as tensors within a constant
    node. The output name of the constant nodes corresponds to the input name of the node that uses this constant
    tensor."""

    def to_int_list(array):
        return [int(i) for i in array.flatten()]

    array = get_constant_tensor_array(onnx_model, constant_output_name)
    if array is not None:
        return to_int_list(array)

    raise ValueError(f"Cannot find {constant_output_name}")


def get_constant_tensor_array(onnx_model: ModelProto, constant_output_name: str):
    """Return a constant tensor as a numpy array while preserving its rank."""
    for initializer in onnx_model.graph.initializer:
        if initializer.name == constant_output_name:
            return numpy_helper.to_array(initializer)

    for node in onnx_model.graph.node:
        if node.op_type == "Constant" and node.output[0] == constant_output_name:
            for attr in node.attribute:
                if attr.name == "value":
                    return numpy_helper.to_array(attr.t)

    evaluated = evaluate_constant_tensor(onnx_model, constant_output_name)
    if evaluated is not None:
        return evaluated

    return None


def evaluate_constant_tensor(onnx_model: ModelProto, output_name: str):
    """Evaluate simple shape-only ONNX expressions used as Slice bounds."""
    producer = next((node for node in onnx_model.graph.node if output_name in node.output), None)
    if producer is None:
        return None

    if producer.op_type == "Shape":
        return np.array(get_onnx_tensor_shape(producer.input[0], onnx_model), dtype=int)

    if producer.op_type == "Gather":
        data = evaluate_constant_tensor(onnx_model, producer.input[0])
        indices = get_constant_tensor_array(onnx_model, producer.input[1])
        axis = get_axis_attribute(producer)
        if data is None or indices is None:
            return None
        return np.take(data, indices, axis=axis)

    if producer.op_type in ("Add", "Div", "Mul"):
        lhs = evaluate_constant_tensor(onnx_model, producer.input[0])
        if lhs is None:
            try:
                lhs = np.array(get_constant_tensor_int(onnx_model, producer.input[0]), dtype=int)
            except ValueError:
                return None
        rhs = evaluate_constant_tensor(onnx_model, producer.input[1])
        if rhs is None:
            try:
                rhs = np.array(get_constant_tensor_int(onnx_model, producer.input[1]), dtype=int)
            except ValueError:
                return None

        if producer.op_type == "Add":
            return lhs + rhs
        if producer.op_type == "Mul":
            return lhs * rhs
        return lhs // rhs

    if producer.op_type == "Unsqueeze":
        data = evaluate_constant_tensor(onnx_model, producer.input[0])
        if data is None:
            try:
                data = np.array(get_constant_tensor_int(onnx_model, producer.input[0]), dtype=int)
            except ValueError:
                return None
        axes = get_constant_tensor_int(onnx_model, producer.input[1])
        for axis in sorted(axes):
            data = np.expand_dims(data, axis=axis)
        return data

    if producer.op_type == "Concat":
        values = []
        for input_name in producer.input:
            value = evaluate_constant_tensor(onnx_model, input_name)
            if value is None:
                try:
                    value = np.array(get_constant_tensor_int(onnx_model, input_name), dtype=int)
                except ValueError:
                    return None
            values.append(value)
        return np.concatenate(values, axis=get_axis_attribute(producer))

    return None


def get_axis_attribute(node: NodeProto):
    """Find the value of the axis associated with this ONNX node"""
    ATTR_NAME = "axis"
    DEFAULT = -1

    try:
        value = get_attribute_as_ints(node, ATTR_NAME)
    except ValueError:
        return DEFAULT
    if not isinstance(value, int):
        raise ValueError(f"{ATTR_NAME} attribute as list of ints not supported")
    return value


def get_split_attribute(node: NodeProto, onnx_model: ModelProto):
    output_name = next(n for n in node.input if "split" in n.lower())
    return get_constant_tensor_int(onnx_model, output_name)


def get_slice_attributes(node: NodeProto, onnx_model: ModelProto):
    """Get the `starts`, `ends`, `axes` and `steps` tensors for a slice node.
    NOTE: this assumes that the attributes are given as inputs in this order"""
    if len(node.input) not in (4, 5):
        raise NotImplementedError("Unsure how to get slice attributes from Node")

    starts_output_name, ends_output_name, axes_output_name = node.input[1:4]

    starts_value = get_constant_tensor_int(onnx_model, starts_output_name)
    ends_value = get_constant_tensor_int(onnx_model, ends_output_name)
    axes_value = get_constant_tensor_int(onnx_model, axes_output_name)
    if len(node.input) == 5:
        steps_value = get_constant_tensor_int(onnx_model, node.input[4])
    else:
        steps_value = [1] * len(starts_value)
    return starts_value, ends_value, axes_value, steps_value
