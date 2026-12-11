# CIFAR-10 CNN with Custom OpenCL Inference

A complete image-classification pipeline combining PyTorch model training with custom C++ and OpenCL inference.

The project trains a CNN on CIFAR-10, exports its trained parameters, and runs the network through six custom OpenCL kernels on an Intel Haswell integrated GPU.

The goal is to implement and understand the complete inference path rather than relying on a prebuilt inference runtime.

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

The implementation was developed and tested using the legacy Beignet Gen OCL driver on Haswell hardware. The runtime setup is hardware- and driver-specific.

## Dependencies and Setup

### System packages

```bash
sudo apt update
sudo apt install build-essential pkg-config ocl-icd-opencl-dev opencl-headers
```

A working OpenCL runtime and compatible driver are also required.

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

For the Beignet runtime setup used during development:

```bash
LD_LIBRARY_PATH="$HOME/Downloads/beignet-stage/lib/beignet:/usr/lib/x86_64-linux-gnu" \
    ./cnn_inference input.bin
```

The program loads model parameters, initializes OpenCL, builds and executes all six kernels, and compares the resulting logits against the PyTorch reference.

## Numerical Validation

Each of the six OpenCL kernels was tested against its corresponding PyTorch reference output.

Example integrated result using CIFAR-10 test image index 0:

| Metric | Result |
|---|---:|
| Maximum absolute logit error | 2.5034e-06 |
| RMSE | 1.14357e-06 |
| GPU prediction | Cat (class 3) |
| PyTorch prediction | Cat (class 3) |

All six CNN stages executed successfully on the GPU, with close numerical agreement against PyTorch.

## Project Scope

This project focuses on:

- Understanding CNN inference at the operator level.
- Implementing convolution, max pooling, and fully connected layers using OpenCL.
- Managing model parameters and intermediate tensors in a C++ GPU inference pipeline.
- Validating GPU results against a PyTorch reference implementation.

The emphasis is on implementation and numerical correctness, not performance benchmarking.

## License

A license will be added separately.
