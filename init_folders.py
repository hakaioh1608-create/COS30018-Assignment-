import os

# Define the project structure
folders = [
    "data/raw",
    "data/processed",
    "data/mnist",
    "models",
    "notebooks",
    "src/gui",
    "tests",
    "docs"
]

# Standard headers for all python files to ensure synchronization
python_files = {
    "src/preprocessing.py": "# Task 1: Image Preprocessing (Grayscale, Resize, Binarization)\n",
    "src/segmentation.py": "# Task 2: Image Segmentation (Extracting individual digits)\n",
    "src/model_defs.py": "# Task 3: CNN Model Definition using PyTorch\n",
    "src/train.py": "# Task 3: Training Script for the ML Model\n",
    "src/evaluate.py": "# Task 4: Evaluation and Performance Testing\n",
    "src/solver.py": "# Extension: Arithmetic Expression Solver\n",
    "src/gui/app.py": "# GUI Implementation using Tkinter\n",
    "main.py": "# Entry point for the Handwritten Number Recognition System\n"
}

def setup_project():
    """
    Initialize the project directory structure and synchronized source files.
    """
    print("Starting project initialization...")

    # Create directories
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"[Created Folder] {folder}")

    # Create python files with English headers
    for filepath, header in python_files.items():
        if not os.path.exists(filepath):
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(header)
                f.write("import numpy as np\n")
                f.write("import cv2\n")
            print(f"[Created File] {filepath}")

    print("\n✅ Initialization complete. All files are synchronized.")

if __name__ == "__main__":
    setup_project()