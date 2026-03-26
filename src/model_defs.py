# Task 3: CNN and MLP Model Definitions using PyTorch
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    """
    Convolutional Neural Network for Digit Recognition.
    Established as one of the best models for image classification.
    """
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # First convolutional layer: 1 input channel (grayscale), 32 filters
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # Second convolutional layer: 32 input, 64 filters
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # Max pooling layer to reduce spatial dimensions
        self.pool = nn.MaxPool2d(2, 2)
        # Fully connected layers
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10) # 10 outputs for digits 0-9

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) # Layer 1 -> ReLU -> Pool
        x = self.pool(F.relu(self.conv2(x))) # Layer 2 -> ReLU -> Pool
        x = x.view(-1, 64 * 7 * 7)           # Flatten the tensor
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class SimpleMLP(nn.Module):
    """
    Multi-Layer Perceptron (Basic Neural Network) for comparison.
    """
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x