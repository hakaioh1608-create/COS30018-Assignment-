# Task 2: Image Segmentation (Extracting individual digits)
import numpy as np
import cv2
from src.preprocessing import preprocess_image

def segment_digits(image_path):
    """
    Find and extract individual digits from an image containing multiple numbers.
    Returns a list of preprocessed 28x28 images.
    """
    # 1. Load the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Image not found at {image_path}")

    # 2. Preprocess for contour detection
    # Convert to grayscale and use thresholding to find shapes
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. Find contours (shapes) in the image
    # cv2.RETR_EXTERNAL retrieves only the outermost outlines
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 4. Filter and sort contours from left to right
    # Sorting is critical to ensure the numbers are read in the correct order
    digit_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter out very small noise based on area or dimensions
        if w > 5 and h > 10:
            digit_boxes.append((x, y, w, h))

    # Sort by the 'x' coordinate (left to right)
    digit_boxes.sort(key=lambda x: x[0])

    # 5. Extract and preprocess each digit
    segmented_digits = []
    for i, (x, y, w, h) in enumerate(digit_boxes):
        # Extract the region of interest (ROI)
        # Add a small buffer around the digit for better context
        margin = 5
        roi = img[max(0, y-margin):min(img.shape[0], y+h+margin), 
                  max(0, x-margin):min(img.shape[1], x+w+margin)]
        
        # Save temporary cropped image to test Task 1's function
        tmp_path = f"data/processed/digit_{i}.png"
        cv2.imwrite(tmp_path, roi)
        
        # Use Task 1's function to normalize to 28x28
        processed_digit = preprocess_image(tmp_path)
        segmented_digits.append(processed_digit)

    return segmented_digits

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import os

    # Test logic for Task 2
    test_path = "data/raw/multi_digits.png" # Create an image with "26" or "123"
    
    if not os.path.exists(test_path):
        print(f"❌ Please provide a test image with multiple digits at {test_path}")
    else:
        print(f"Testing Segmentation on {test_path}...")
        digits = segment_digits(test_path)
        print(f"✅ Found {len(digits)} digits.")

        # Display all detected digits
        fig, axes = plt.subplots(1, len(digits), figsize=(len(digits)*3, 3))
        if len(digits) == 1: axes = [axes] # Handle single digit case
        
        for i, d in enumerate(digits):
            axes[i].imshow(d, cmap='gray')
            axes[i].set_axis_off()
            axes[i].set_title(f"Digit {i+1}")
        
        plt.tight_layout()
        plt.show()