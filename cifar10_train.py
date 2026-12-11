import torch
import torch.nn as nn
import torch.nn.functional as F

class CIFAR10CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


# model = CIFAR10CNN()


from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Dataset preparation
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

train_data = datasets.CIFAR10(
    root="./data", train=True,
    download=True, transform=transform
)

test_data = datasets.CIFAR10(
    root="./data", train=False,
    download=True, transform=transform
)

train_loader = DataLoader(
    train_data, batch_size=128,
    shuffle=True, num_workers=2
)

test_loader = DataLoader(
    test_data, batch_size=128,
    shuffle=False, num_workers=2
)

# Model, loss function and optimizer
torch.set_num_threads(2)

model = CIFAR10CNN()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training
EPOCHS = 5

for epoch in range(EPOCHS):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    accuracy = 100.0 * correct / total

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"Loss: {epoch_loss:.4f} "
        f"Training accuracy: {accuracy:.2f}%"
    )
# Evaluate on the test dataset.
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

test_accuracy = 100.0 * correct / total

print(f"Test accuracy: {test_accuracy:.2f}%")

# Save trained PyTorch model.
torch.save(model.state_dict(), "cifar10_cnn.pth")

# Export to ONNX.
model.eval()
dummy_input = torch.randn(1, 3, 32, 32)

torch.onnx.export(
    model,
    dummy_input,
    "cifar10_cnn.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17
)

print("Saved PyTorch and ONNX models.")