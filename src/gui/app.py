# Task GUI: User Interface for Handwritten Number Recognition
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os

# Import our logic from other tasks
from src.evaluate import test_full_pipeline, load_model

class HNRS_App:
    def __init__(self, root):
        self.root = root
        self.root.title("COS30018 - Handwritten Number Recognition System")
        self.root.geometry("800x600")

        # Configuration
        self.selected_model_type = tk.StringVar(value="CNN")
        self.current_image_path = None

        self.setup_ui()

    def setup_ui(self):
        # 1. Header
        header = tk.Label(self.root, text="Handwritten Number Recognition (HNRS)", 
                          font=("Arial", 20, "bold"), pady=20)
        header.pack()

        # 2. Control Panel (Model Selection)
        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=10)

        tk.Label(control_frame, text="Select Model:", font=("Arial", 12)).grid(row=0, column=0, padx=10)
        tk.Radiobutton(control_frame, text="CNN (High Accuracy)", variable=self.selected_model_type, 
                       value="CNN").grid(row=0, column=1, padx=5)
        tk.Radiobutton(control_frame, text="MLP (Baseline)", variable=self.selected_model_type, 
                       value="MLP").grid(row=0, column=2, padx=5)

        # 3. Image Display Area
        self.canvas = tk.Canvas(self.root, width=400, height=300, bg="gray", highlightthickness=2)
        self.canvas.pack(pady=20)
        self.canvas_text = self.canvas.create_text(200, 150, text="No Image Loaded", fill="white")

        # 4. Buttons
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Load Image", command=self.load_image, 
                  width=15, height=2, bg="#2196F3", fg="white").grid(row=0, column=0, padx=10)
        
        tk.Button(btn_frame, text="Recognize", command=self.recognize, 
                  width=15, height=2, bg="#4CAF50", fg="white").grid(row=0, column=1, padx=10)

        # 5. Result Display
        self.result_label = tk.Label(self.root, text="Result: ____", font=("Arial", 18, "bold"), fg="blue")
        self.result_label.pack(pady=20)

    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg")])
        if file_path:
            self.current_image_path = file_path
            # Display image on canvas
            img = Image.open(file_path)
            img.thumbnail((400, 300))
            self.tk_img = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(200, 150, image=self.tk_img)
            self.result_label.config(text="Result: ____")

    def recognize(self):
        if not self.current_image_path:
            messagebox.showwarning("Warning", "Please load an image first!")
            return

        try:
            # Call our Task 4 Integration logic
            # Note: We need a slight modification to test_full_pipeline to accept model_type
            model_path = f"models/best_{self.selected_model_type.get().lower()}.pth"
            
            if not os.path.exists(model_path):
                messagebox.showerror("Error", f"Model file {model_path} not found! Please train it first.")
                return

            # Perform Recognition
            result = test_full_pipeline(self.current_image_path)
            self.result_label.config(text=f"Result: {result}")

        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = HNRS_App(root)
    root.mainloop()