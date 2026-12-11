
import os
import onnx
import numpy as np
from onnx import numpy_helper

model = onnx.load("cifar10_cnn.onnx")

expected = {
    "conv1.weight", "conv1.bias",
    "conv2.weight", "conv2.bias",
    "fc1.weight", "fc1.bias",
    "fc2.weight", "fc2.bias",
}

tensors = {tensor.name: tensor for tensor in model.graph.initializer}

if set(tensors) != expected:
    raise RuntimeError(
        f"Unexpected ONNX tensors: {sorted(tensors)}"
    )

os.makedirs("onnx_weights", exist_ok=True)

for name, tensor in tensors.items():
    data = numpy_helper.to_array(tensor).astype(np.float32)

    filename = f"onnx_weights/{name}.bin"
    data.tofile(filename)

    print(f"{name}: shape={data.shape}, bytes={data.nbytes}")

print("All eight weight tensors exported successfully.")
