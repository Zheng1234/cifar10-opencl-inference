
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torchvision import datasets, transforms

class CIFAR10CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


torch.set_num_threads(2)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

test_data = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

model = CIFAR10CNN()
model.load_state_dict(
    torch.load("cifar10_cnn.pth", map_location="cpu", weights_only=True)
)
model.eval()

# Select one test image.
import sys

# Select test image by command-line index.
image_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0

if not 0 <= image_index < len(test_data):
    raise ValueError(
        f"Image index must be between 0 and {len(test_data) - 1}"
    )

image, label = test_data[image_index]
image = image.unsqueeze(0)

print("Selected test image:", image_index)

# PyTorch reference for Conv1 + ReLU.
with torch.no_grad():
    output = F.relu(model.conv1(image))
    output = model.pool(output)
    output = F.relu(model.conv2(output))
    output = model.pool(output)

# Export contiguous FP32 binary data.
np.asarray(image.squeeze(0), dtype=np.float32).tofile(
    "input.bin"
)

np.asarray(output.squeeze(0), dtype=np.float32).tofile(
    "maxpool2_reference.bin"
)
# Fully connected layer 1 + ReLU reference.
flattened = torch.flatten(output, 1)
fc1_output = F.relu(model.fc1(flattened))

np.asarray(fc1_output.squeeze(0).detach(), dtype=np.float32).tofile(
    "fc1_reference.bin"
)
# Fully connected layer 2 reference (10 class logits).
fc2_output = model.fc2(fc1_output)

np.asarray(fc2_output.squeeze(0).detach(), dtype=np.float32).tofile(
    "fc2_reference.bin"
)
print("Reference data generated")
print("Input shape:", tuple(image.shape))
print("Output shape:", tuple(output.shape))
print("Actual label:", test_data.classes[label])
print("Input values:", image.numel())
print("Output values:", output.numel())

