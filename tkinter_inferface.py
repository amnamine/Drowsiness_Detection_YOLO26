import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------
# Load YOLO model
# ---------------------------
model = YOLO("drowsy.pt")

# ---------------------------
# UI setup
# ---------------------------
root = tk.Tk()
root.title("🚗 Driver Drowsiness Detection")
root.geometry("900x600")
root.configure(bg="#0f172a")

title = tk.Label(
    root,
    text="Driver Drowsiness Detection AI",
    font=("Arial", 20, "bold"),
    bg="#0f172a",
    fg="#38bdf8"
)
title.pack(pady=10)

frame = tk.Frame(root, bg="#1e293b", bd=4, relief="ridge")
frame.pack(pady=10)

img_label = tk.Label(frame, bg="#1e293b")
img_label.pack()

result_label = tk.Label(
    root,
    text="Load image to start",
    font=("Arial", 14, "bold"),
    bg="#0f172a",
    fg="#facc15"
)
result_label.pack(pady=10)

# ---------------------------
# Globals
# ---------------------------
img_path = None
display_img = None

# ---------------------------
# Load image
# ---------------------------
def load_image():
    global img_path, display_img

    img_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )

    if img_path:
        img = Image.open(img_path)
        img = img.resize((500, 350))

        display_img = ImageTk.PhotoImage(img)
        img_label.config(image=display_img)

        result_label.config(text="Image Loaded ✔")

# ---------------------------
# Predict using YOLO built-in plotting
# ---------------------------
def predict():
    global img_path, display_img

    if not img_path:
        result_label.config(text="❌ No image loaded")
        return

    results = model(img_path)

    # ⭐ YOLO BUILT-IN PLOT (NO MANUAL BOXES)
    plotted_img = results[0].plot()

    # Convert BGR → RGB
    plotted_img = cv2.cvtColor(plotted_img, cv2.COLOR_BGR2RGB)

    img_pil = Image.fromarray(plotted_img)
    img_pil = img_pil.resize((500, 350))

    display_img = ImageTk.PhotoImage(img_pil)
    img_label.config(image=display_img)

    # show detected classes (optional)
    names = [model.names[int(cls)] for cls in results[0].boxes.cls]

    if names:
        result_label.config(text="Detected: " + " | ".join(names))
    else:
        result_label.config(text="No drowsiness detected ✔")

# ---------------------------
# Reset
# ---------------------------
def reset():
    global img_path, display_img

    img_path = None
    display_img = None

    img_label.config(image="")
    result_label.config(text="Reset done 🔄")

# ---------------------------
# Buttons
# ---------------------------
btn_frame = tk.Frame(root, bg="#0f172a")
btn_frame.pack(pady=20)

def btn(text, color, cmd):
    return tk.Button(
        btn_frame,
        text=text,
        command=cmd,
        font=("Arial", 12, "bold"),
        bg=color,
        fg="white",
        padx=15,
        pady=8,
        bd=0
    )

btn("📂 Load Image", "#2563eb", load_image).grid(row=0, column=0, padx=10)
btn("🔍 Predict", "#16a34a", predict).grid(row=0, column=1, padx=10)
btn("🔄 Reset", "#dc2626", reset).grid(row=0, column=2, padx=10)

# ---------------------------
# Run
# ---------------------------
root.mainloop()