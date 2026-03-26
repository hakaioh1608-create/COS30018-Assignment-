# Task 4: Evaluation and Performance Testing
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import datasets, transforms
from src.model_defs import SimpleCNN, SimpleMLP
from src.segmentation import segment_digits

def load_model(model_path, model_type='CNN'):
    """Load the trained model weights from the models directory."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN().to(device) if model_type == 'CNN' else SimpleMLP().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def evaluate_on_mnist():
    """Evaluate model performance using the MNIST test dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_set = datasets.MNIST(root='./data/mnist', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_model = load_model('models/best_cnn.pth', 'CNN')
    
    all_preds = []
    all_targets = []
    
    print("Evaluating CNN model on MNIST test set...")
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = cnn_model(data)
            preds = output.argmax(dim=1, keepdim=True)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    # Generate Classification Report
    print("\n--- Classification Report ---")
    print(classification_report(all_targets, all_preds))
    
    # Plot Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - CNN Model')
    plt.show()

def test_full_pipeline(image_path):
    """Integrate Task 1, 2, and 3 to recognize a multi-digit number from an image."""
    print(f"\nTesting Full Pipeline on: {image_path}")
    
    # 1. Segment and Preprocess digits (Task 1 & 2)
    processed_digits = segment_digits(image_path)
    
    # 2. Load Model (Task 3)
    model = load_model('models/best_cnn.pth', 'CNN')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    final_number = ""
    
    # 3. Predict each digit
    with torch.no_grad():
        for digit_img in processed_digits:
            # Convert numpy array to torch tensor and add batch/channel dims
            tensor_digit = torch.from_numpy(digit_img).unsqueeze(0).unsqueeze(0).to(device)
            # Normalize manually to match training
            tensor_digit = (tensor_digit - 0.1307) / 0.3081
            
            output = model(tensor_digit)
            pred = output.argmax(dim=1, keepdim=True).item()
            final_number += str(pred)
            
    print(f"✅ Recognized Number: {final_number}")
    return final_number

if __name__ == "__main__":
    # Part A: Comprehensive Evaluation on MNIST
    evaluate_on_mnist()
    
    # Part B: Integration Test on Multi-digit Image
    test_image = "data/raw/multi_digits.png"
    import os
    if os.path.exists(test_image):
        test_full_pipeline(test_image)