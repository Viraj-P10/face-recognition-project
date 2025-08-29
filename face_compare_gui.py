import face_recognition
import cv2
import sys
import tkinter as tk
from tkinter import filedialog, messagebox

def select_image(prompt):
    root = tk.Tk()
    root.withdraw()  # Hide the root window
    file_path = filedialog.askopenfilename(
        title=prompt,
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
    )
    root.destroy()
    return file_path

def load_and_process_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        messagebox.showerror("Error", f"Could not load image:\n{image_path}")
        sys.exit(1)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return rgb_image

def get_face_encoding(image):
    encodings = face_recognition.face_encodings(image)
    if len(encodings) == 0:
        messagebox.showerror("Error", "No faces found in the selected image.")
        sys.exit(1)
    return encodings[0]

def compare_faces(image1_path, image2_path, tolerance=0.6):
    image1 = load_and_process_image(image1_path)
    image2 = load_and_process_image(image2_path)

    encoding1 = get_face_encoding(image1)
    encoding2 = get_face_encoding(image2)

    results = face_recognition.compare_faces([encoding1], encoding2, tolerance=tolerance)
    return results

if __name__ == "__main__":
    img1_path = select_image("Select the first image")
    if not img1_path:
        messagebox.showinfo("Info", "No image selected. Exiting.")
        sys.exit(0)

    img2_path = select_image("Select the second image")
    if not img2_path:
        messagebox.showinfo("Info", "No image selected. Exiting.")
        sys.exit(0)

    match = compare_faces(img1_path, img2_path)

    if match:
        messagebox.showinfo("Result", "The two images are of the SAME person.")
    else:
        messagebox.showinfo("Result", "The two images are of DIFFERENT people.")
