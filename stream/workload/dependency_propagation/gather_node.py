from zigzag.datatypes import LayerOperand

from stream.node_tensor import NodeTensor
from stream.workload.dependency_propagation.propagation_node import PropagationNode
from stream.workload.node import Node


class GatherNode(PropagationNode):
    """Class that represents an onnx Reshape node."""

    def __init__(
        self,
        node_id: int,
        node_name: str,
        predecessors: list[int],
        gather_axis: int,
        gather_indices: int | list[int],
        input_names: list[str] | None = None,
    ) -> None:
        """Initialize the GatherNode

        Args:
            predecessors: The id of this node's parent.
            gather_axis: Which axis to gather on.
            gather_indices: Indices of elements to be gathered.
        """
        if input_names is None:
            input_names = []
        op_type = "gather"
        super().__init__(node_id, node_name, op_type, input_names)

        self.gather_axis = gather_axis
        self.gather_indices = gather_indices
        match len(predecessors):
            case 0:
                self.input_operand_source = {}
            case 1:
                self.input_operand_source = {LayerOperand("I"): predecessors[0]}
            case 2:
                # `indices` (the second input) are considered as inputs
                self.input_operand_source = {LayerOperand("W"): predecessors[0], LayerOperand("I"): predecessors[1]}
            case _:
                raise ValueError("More than two inputs for GatherNode")

    def propagate(
        self,
        tensor: NodeTensor,
        previous_node: Node | None = None,
        next_node: Node | None = None,
        relevant_axes: list[bool] | None = None,
    ) -> tuple[NodeTensor, list[bool]]:
        """Perform gather operation on the tensor."""
        if relevant_axes is None:
            relevant_axes = [False] * len(tensor.tensor_shape)
        relevant_axes[self.gather_axis] = True

        axis = self.gather_axis - 1 if self.gather_axis < 0 else self.gather_axis
        indices = self.gather_indices if isinstance(self.gather_indices, list) else [self.gather_indices]
        if max(indices) >= tensor.tensor_shape[axis]:
            # Shape-helper Gather nodes index the rank vector produced by ONNX Shape.
            # During dependency propagation we still carry the original data tensor, so
            # the metadata index can be out of bounds for the data tensor itself.
            return tensor, relevant_axes

        return tensor.gather(self.gather_indices, axis=self.gather_axis), relevant_axes
