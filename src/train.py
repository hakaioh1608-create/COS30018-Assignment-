# Task 3: Training Script for the ML Model using MNIST dataset
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from src.model_defs import SimpleCNN, SimpleMLP
import os

def train_model(model_type='CNN', epochs=5):
    # 1. Define transformations for MNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 2. Download and load MNIST dataset
    print(f"Downloading and loading MNIST dataset...")
    train_set = datasets.MNIST(root='./data/mnist', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)

    # 3. Initialize model, loss function, and optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN().to(device) if model_type == 'CNN' else SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 4. Training loop
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if batch_idx % 100 == 99:
                print(f"Epoch {epoch+1}, Batch {batch_idx+1}: Loss = {running_loss/100:.4f}")
                running_loss = 0.0

    # 5. Save the trained model
    os.makedirs('models', exist_ok=True)
    save_path = f"models/best_{model_type.lower()}.pth"
    torch.save(model.state_dict(), save_path)
    print(f"✅ Model saved to {save_path}")

if __name__ == "__main__":
    # Train both models to allow performance comparison as required
    train_model(model_type='CNN', epochs=3)
    train_model(model_type='MLP', epochs=3)