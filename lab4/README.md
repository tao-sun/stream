# Lab 4: YOLOv8n ONNX Design

## Objective
This lab runs Stream directly on `lab4/inputs/workload/yolov8n.onnx`. The model is not converted to a YAML workload.

The accelerator is a small heterogeneous design:

- cores `0`-`3`: TPU-like convolution cores
- core `4`: pooling engine
- core `5`: SIMD engine for elementwise compute
- core `6`: off-chip DRAM controller

## Running
Use the `stream` conda environment from the repository root:

```bash
conda run -n stream python lab4/main.py
```

Outputs are written under `lab4/outputs/<experiment-id>/`.

The driver uses layer-by-layer mode. The full YOLOv8n detection head contains multi-input Concat and shape/indexing
paths that are parsed from ONNX, but they are not a good fit for Stream's current fused tensor propagation assumptions.

## Inputs
- Workload: `inputs/workload/yolov8n.onnx`
- Hardware: `inputs/hardware/yolov8n_hda.yaml`
- Mapping: `inputs/mapping/mapping.yaml`

The ONNX export contains Conv, Sigmoid, Mul, Add, MaxPool, Split, Concat, Resize, Slice, Reshape, Transpose, Softmax, Sub, and Div nodes. The mapping assigns Conv nodes to the TPU-like cores, MaxPool nodes to the pooling core, and supported elementwise compute to the SIMD core. Shape/data-movement nodes are parsed from the ONNX graph directly.
