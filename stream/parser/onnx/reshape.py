from stream.onnx_utils import get_onnx_output_shapes
from stream.parser.onnx.operator_parser import OnnxOperatorParser
from stream.workload.dependency_propagation.reshape_node import ReshapeNode


class ReshapeParser(OnnxOperatorParser):
    """Parses an onnx reshape operator into a ReshapeNode."""

    def generate_node(self):
        predecessors = [
            node_id for node_id, outputs in self.nodes_outputs.items() if self.node.input[0] in outputs
        ]
        assert len(predecessors) == 1, "An ONNX reshape node should have exactly one data input"
        predecessor = predecessors[0]

        # The operator shape is saved as the second input, so we need to get the input's dimension shape
        shape = get_onnx_output_shapes(self.node, self.onnx_model)[0]
        input_names = list(self.node.input)

        return ReshapeNode(
            node_id=self.node_id,
            node_name=self.node.name,
            predecessor=predecessor,
            shape=shape,
            input_names=input_names,
        )
