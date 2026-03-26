# main.py - Entry point for the system
import tkinter as tk
from src.gui.app import HNRS_App

if __name__ == "__main__":
    root = tk.Tk()
    app = HNRS_App(root)
    root.mainloop()