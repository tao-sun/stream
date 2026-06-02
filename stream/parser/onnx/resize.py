from zigzag.parser.onnx.utils import get_node_input_output_dimension_shapes

from stream.parser.onnx.operator_parser import OnnxOperatorParser
from stream.workload.dependency_propagation.resize_node import ResizeNode


class ResizeParser(OnnxOperatorParser):
    """Parses an ONNX Resize operator into a ResizeNode."""

    def generate_node(self):
        predecessors = self.get_node_predecessors()
        if len(predecessors) != 1:
            raise ValueError("Resize node should have exactly one variable input")
        input_shape, output_shape = get_node_input_output_dimension_shapes(self.node, self.onnx_model)

        return ResizeNode(
            node_id=self.node_id,
            node_name=self.node.name,
            predecessor=predecessors[0],
            input_shape=tuple(input_shape),
            output_shape=tuple(output_shape),
            input_names=list(self.node.input),
        )
