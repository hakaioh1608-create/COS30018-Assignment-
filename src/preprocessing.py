# Task 1: Image Preprocessing (Grayscale, Resize, Binarization)
import numpy as np
import cv2

def preprocess_image(image_path):
    """
    Standardize the input image to match MNIST format (28x28, grayscale, inverted).
    """
    # 1. Load the image in grayscale
    # MNIST images are grayscale by default 
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise ValueError(f"Image not found at {image_path}")

    # 2. Noise reduction using Gaussian Blur
    # Helps in better binarization by smoothing out background noise
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # 3. Binarization (Otsu's Thresholding)
    # Converts image to pure black and white 
    # Standard user input is usually black ink on white paper
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 4. Find the bounding box of the digit
    # This helps in centering the digit similar to MNIST standards
    coords = cv2.findNonZero(thresh)
    x, y, w, h = cv2.boundingRect(coords)
    digit_roi = thresh[y:y+h, x:x+w]

    # 5. Add padding to keep the aspect ratio
    # MNIST digits are centered in a 28x28 frame with padding
    pad = 10
    digit_padded = cv2.copyMakeBorder(digit_roi, pad, pad, pad, pad, 
                                      cv2.BORDER_CONSTANT, value=0)

    # 6. Resize to 28x28 pixels
    # Final format must match the ML model requirements 
    final_img = cv2.resize(digit_padded, (28, 28), interpolation=cv2.INTER_AREA)

    # 7. Normalization
    # Scale pixel values from [0, 255] to [0.0, 1.0] for the neural network
    normalized_img = final_img.astype('float32') / 255.0

    return normalized_img

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import os

    
    test_path = "data/raw/test_digit.png"

    if not os.path.exists(test_path):
        print(f"❌ Error: Please put an image at {test_path} first!")
    else:
        
        processed = preprocess_image(test_path)
        
         
        print(f"✅ Success! Output shape: {processed.shape}") 
        plt.imshow(processed, cmap='gray')
        plt.title("Task 1: Preprocessed Digit")
        plt.show()