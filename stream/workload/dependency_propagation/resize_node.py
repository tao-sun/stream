import numpy as np
from zigzag.datatypes import Constants

from stream.node_tensor import NodeTensor
from stream.workload.dependency_propagation.propagation_node import PropagationNode
from stream.workload.node import Node


class ResizeNode(PropagationNode):
    """Class that represents an ONNX Resize node."""

    def __init__(
        self,
        node_id: int,
        node_name: str,
        predecessor: int,
        input_shape: tuple[int, ...],
        output_shape: tuple[int, ...],
        input_names: list[str] | None = None,
    ) -> None:
        if input_names is None:
            input_names = []
        super().__init__(node_id, node_name, "resize", input_names)
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.input_operand_source = {Constants.LAYER_OP_I: predecessor}

    def propagate(
        self,
        tensor: NodeTensor,
        previous_node: Node | None = None,
        next_node: Node | None = None,
        relevant_axes: list[bool] | None = None,
    ) -> tuple[NodeTensor, list[bool]]:
        resized_tensor = tensor.as_ndarray()
        for axis, (input_size, output_size) in enumerate(zip(self.input_shape, self.output_shape, strict=True)):
            if input_size == output_size:
                continue
            if output_size % input_size != 0:
                raise NotImplementedError(
                    f"Resize from {self.input_shape} to {self.output_shape} has non-integer scale on axis {axis}"
                )
            resized_tensor = np.repeat(resized_tensor, output_size // input_size, axis=axis)

        if relevant_axes is None:
            relevant_axes = [False] * len(tensor.tensor_shape)

        return resized_tensor.view(NodeTensor), relevant_axes
