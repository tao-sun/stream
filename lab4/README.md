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

## Metrics
Stream reports latency in cycles and energy in pJ in the saved SCME file:

```text
lab4/outputs/<experiment-id>/scme.pickle
```

Run this Python snippet in the `stream` conda environment to print latency, energy, and throughput assuming a 1 GHz clock:

```python
from zigzag.utils import pickle_load

p = "lab4/outputs/<experiment-id>/scme.pickle"
s = pickle_load(p)

clock_hz = 1e9
batch_size = 1
latency_s = s.latency / clock_hz

print(f"Latency: {s.latency:.3f} cycles = {latency_s * 1e3:.3f} ms @ 1 GHz")
print(f"Energy: {s.energy:.3f} pJ = {s.energy / 1e9:.6f} mJ")
print(f"Throughput: {batch_size / latency_s:.3f} FPS @ 1 GHz")

mm = s.accelerator.memory_manager

for mem, timeline in mm.top_instance_stored_cumsum.items():
    peak_bits = max(timeline[:, 1])
    peak_bytes = peak_bits / 8
    capacity_bytes = mm.top_instance_capacities[mem] / 8

    if peak_bytes > 0:
        print(
            f"{mem}: peak = {peak_bytes / 1024**2:.3f} MB "
            f"/ capacity = {capacity_bytes / 1024**2:.3f} MB"
        )
```

Replace `<experiment-id>` with the generated output folder name, for example
`yolov8n_hda-yolov8n_128-lbl-fixed-genetic_algorithm`.

The formulas are:

```text
latency_seconds = latency_cycles / 1e9
energy_mJ = energy_pJ / 1e9
throughput_FPS = batch_size / latency_seconds
               = batch_size * 1e9 / latency_cycles
```

The default batch size for these ONNX runs is `1`, so throughput is normally `1e9 / latency_cycles` FPS when using the 1 GHz assumption.

The driver uses layer-by-layer mode. The full YOLOv8n detection head contains multi-input Concat and shape/indexing
paths that are parsed from ONNX, but they are not a good fit for Stream's current fused tensor propagation assumptions.

## Inputs
- Workload: `inputs/workload/yolov8n.onnx`
- Hardware: `inputs/hardware/yolov8n_hda.yaml`
- Mapping: `inputs/mapping/mapping.yaml`

The ONNX export contains Conv, Sigmoid, Mul, Add, MaxPool, Split, Concat, Resize, Slice, Reshape, Transpose, Softmax, Sub, and Div nodes. The mapping assigns Conv nodes to the TPU-like cores, MaxPool nodes to the pooling core, and supported elementwise compute to the SIMD core. Shape/data-movement nodes are parsed from the ONNX graph directly.
