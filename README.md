# CIFAR-10 CNN with Custom OpenCL Inference

A complete image-classification pipeline combining PyTorch model training with custom C++17 and OpenCL inference.

The project trains a CNN on CIFAR-10, exports its trained parameters, and executes the network through six custom OpenCL kernels on Intel Haswell integrated graphics or an OpenCL CPU device.

The goal is to implement and understand the complete inference path rather than relying on a prebuilt inference runtime.

[![OpenCL CI](https://github.com/Zheng1234/cifar10-opencl-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/Zheng1234/cifar10-opencl-inference/actions/workflows/ci.yml)

## Network Architecture

The CNN contains 545,098 trainable parameters.

| Stage | Operation | Output Shape |
|---|---|---|
| Input | CIFAR-10 RGB image | 3 × 32 × 32 |
| 1 | Conv2D (3 → 32) + ReLU | 32 × 32 × 32 |
| 2 | MaxPool (2 × 2) | 32 × 16 × 16 |
| 3 | Conv2D (32 → 64) + ReLU | 64 × 16 × 16 |
| 4 | MaxPool (2 × 2) | 64 × 8 × 8 |
| 5 | Flatten | 4096 |
| 6 | Fully connected (4096 → 128) + ReLU | 128 |
| 7 | Fully connected (128 → 10) | 10 classes |

## Development Environment

| Component | Configuration |
|---|---|
| Laptop | Dell Inspiron 5447 |
| CPU | Intel Core i7-4510U |
| GPU | Intel HD Graphics 4400 (Haswell-ULT GT2) |
| OS | Ubuntu 22.04.5 LTS |
| Kernel | Linux 5.15 |
| Compiler | GCC 11.4 |
| Python | 3.10 |
| PyTorch | 2.6.0 (CPU build) |
| ONNX | 1.23.2 |
| OpenCL | 1.2 |
| GPU OpenCL runtime | Beignet Gen OCL |
| CPU OpenCL runtime | PoCL |

The GPU implementation was developed and tested using the legacy Beignet Gen OCL driver on Haswell hardware. PoCL provides a separate CPU execution path using the same OpenCL kernels.

## Dependencies and Setup

### System packages

```bash
sudo apt update
sudo apt install build-essential pkg-config ocl-icd-opencl-dev opencl-headers
```

For CPU OpenCL execution and testing with PoCL:

```bash
sudo apt install pocl-opencl-icd
```

A compatible OpenCL runtime is required. GPU execution requires a compatible GPU driver; CPU execution can use PoCL.

### Python environment

```bash
python3 -m venv .venv-torch
source .venv-torch/bin/activate
pip install -r requirements.txt
```

## Model Training and Weight Export

### 1. Train the CNN

```bash
python cifar10_train.py
```

The script downloads CIFAR-10, trains the network, and saves:

- `cifar10_cnn.pth` — PyTorch checkpoint.
- `cifar10_cnn.onnx` — ONNX model.

### 2. Export model weights

```bash
python export_onnx_weights.py
```

This extracts eight trained weight and bias tensors from ONNX and saves them as FP32 binary files in `onnx_weights/`.

### 3. Generate reference data

```bash
python generate_reference.py 0
```

The optional argument selects a CIFAR-10 test image index. The script generates the input tensor and PyTorch reference outputs.

## Build and Run OpenCL Inference

### Compile

```bash
g++ -O2 -std=c++17 cnn_inference.cpp -o cnn_inference \
    $(pkg-config --cflags --libs OpenCL)
```

### Run

Select the OpenCL device at runtime:

```bash
# Intel Haswell GPU
./cnn_inference input.bin gpu

# PoCL CPU
./cnn_inference input.bin cpu
```

If no device argument is provided, the program defaults to GPU selection.

The program loads model parameters, initializes the selected OpenCL device, builds and executes all six kernels, and compares the resulting logits against the PyTorch reference.

## Cross-Device Numerical Validation

The same C++ inference application and six OpenCL kernels have been validated on two different OpenCL implementations.

### Tested environments

| Environment | OpenCL implementation | Device | Result |
|---|---|---|---|
| Local GPU | Intel Gen OCL (Beignet) | Intel HD Graphics Haswell GT2 | PASS |
| Local CPU | PoCL | Intel Core i7-4510U | PASS |
| GitHub Actions | PoCL | Ubuntu 24.04 CPU runner | PASS |

### Numerical comparison

All cross-device comparisons use the same CIFAR-10 test image (index 0), generated as `input.bin`, and the same PyTorch reference logits stored in `fc2_reference.bin`.

- Input: input.bin, generated from test image index 0.
- GPU: Intel Haswell.
- Local CPU: Intel i7-4510U / PoCL.
- CI CPU: AMD EPYC 7763 / PoCL.
- Reference: PyTorch logits from the same input.
All cross-device comparisons use the same CIFAR-10 test image (index 0) and the same PyTorch reference logits.

| Class | Intel GPU | Local Intel CPU | PyTorch |
|---|---:|---:|---:|
| Cat | 4.09128 | 4.09128 | 4.09128 |
| Dog | 1.94269 | 1.94269 | 1.94269 |
| Ship | 3.29401 | 3.29401 | 3.29401 |

The numerical results demonstrate close agreement between the custom OpenCL implementation and PyTorch across the tested devices.

The validation checks both:

- **Prediction match:** The predicted CIFAR-10 class must match PyTorch.
- **Numerical match:** The maximum absolute difference between the ten logits must remain within the specified tolerance.

GitHub Actions automatically installs PoCL, compiles the inference program, executes all six CNN stages on the AMD EPYC CPU, and performs numerical validation against the same reference.

The CI workflow validates CPU execution. Intel GPU execution is validated locally on the Haswell hardware.

The numerical acceptance threshold is `1e-4`. Both implementations produce errors substantially below this threshold and agree with the PyTorch prediction.

### Continuous Integration

GitHub Actions automatically:

1. Installs OpenCL development dependencies and the PoCL runtime.
2. Compiles the C++ inference application.
3. Executes the complete CNN pipeline using PoCL.
4. Compares the ten output logits against the PyTorch reference.
5. Checks numerical error and prediction agreement.

The CI workflow validates CPU OpenCL execution. Intel GPU execution and GPU-specific behavior are validated separately on the local Haswell system.

## Project Scope

This project focuses on:

- Understanding CNN inference at the operator level.
- Implementing convolution, max pooling, and fully connected layers using OpenCL.
- Managing model parameters and intermediate tensors in a C++ inference pipeline.
- Supporting runtime selection between OpenCL CPU and GPU devices.
- Validating numerical results against a PyTorch reference implementation.
- Automating CPU OpenCL validation through GitHub Actions.

The emphasis is on implementation and numerical correctness, not performance benchmarking.

## License

A license will be added separately.