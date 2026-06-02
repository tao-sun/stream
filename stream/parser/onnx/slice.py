from stream.onnx_utils import get_slice_attributes
from stream.parser.onnx.operator_parser import OnnxOperatorParser
from stream.workload.dependency_propagation.slice_node import SliceNode


class SliceParser(OnnxOperatorParser):
    """Parses an onnx gather operator into a SliceNode."""

    def generate_node(self):
        if len(self.node.output) > 1:
            raise NotImplementedError("Slice node with multiple output slices not yet supported.")

        # Single predecessor
        predecessors = [
            node_id for node_id, outputs in self.nodes_outputs.items() if self.node.input[0] in outputs
        ]
        if len(predecessors) != 1:
            raise ValueError("Slice node should have exactly one data input")
        predecessor = predecessors[0]

        starts_value, ends_value, axes_value, steps_value = get_slice_attributes(self.node, self.onnx_model)
        input_names = list(self.node.input)
        output_names = list(self.node.output)

        return SliceNode(
            node_id=self.node_id,
            node_name=self.node.name,
            predecessor=predecessor,
            starts=starts_value,
            ends=ends_value,
            axes=axes_value,
            steps=steps_value,
            input_names=input_names,
            output_names=output_names,
        )
