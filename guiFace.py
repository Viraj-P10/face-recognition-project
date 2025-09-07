import face_recognition
import tkinter as tk
from tkinter import filedialog, messagebox
import csv
import os
import numpy as np
import cv2
import tempfile
from PIL import Image, ImageTk

class FaceRecognitionApp:
    def __init__(self, master, dataset_folder, csv_file):
        self.master = master
        self.master.title("Face Recognition App")

        self.dataset_folder = dataset_folder
        self.csv_file = csv_file
        self.encoded_dataset = []

        # GUI Elements (set up BEFORE loading dataset)
        self.label = tk.Label(master, text="Choose an option to input image:")
        self.label.pack(pady=10)

        self.upload_btn = tk.Button(master, text="Upload Image", command=self.upload_image)
        self.upload_btn.pack(pady=5)

        self.camera_btn = tk.Button(master, text="Capture from Camera", command=self.capture_from_camera)
        self.camera_btn.pack(pady=5)

        self.image_label = tk.Label(master)
        self.image_label.pack(pady=10)

        self.result_label = tk.Label(master, text="", font=("Arial", 14))
        self.result_label.pack(pady=10)

        self.temp_capture_file = None

        # Load dataset on start (after result_label is defined)
        self.load_and_encode_dataset()

    def load_and_encode_dataset(self):
        self.update_status("Loading dataset and computing encodings...")
        entries = self.load_dataset(self.csv_file, self.dataset_folder)
        self.encoded_dataset = self.compute_encodings(entries)
        self.update_status(f"Loaded and encoded {len(self.encoded_dataset)} faces.")

    def load_dataset(self, csv_file, dataset_folder):
        entries = []
        try:
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    img_path = os.path.join(dataset_folder, row['image_filename'])
                    entries.append((img_path, row['mobile_number']))
            return entries
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load dataset CSV: {e}")
            return []

    def compute_encodings(self, entries):
        encoded = []
        for img_path, num in entries:
            try:
                img = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(img)
                if encodings:
                    encoded.append((np.array(encodings[0]), num))
                else:
                    print(f"No face found in image: {img_path}")
            except Exception as e:
                print(f"Error processing image {img_path}: {e}")
        return encoded

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title='Select an image',
            filetypes=[('Image Files', '*.png *.jpg *.jpeg')]
        )
        if not file_path:
            return
        self.process_image(file_path)

    def capture_from_camera(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera")
            return

        cv2.namedWindow("Camera - Press c to capture, q to quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                messagebox.showerror("Error", "Failed to grab frame from camera")
                break

            cv2.imshow("Camera - Press c to capture, q to quit", frame)
            key = cv2.waitKey(1)
            if key & 0xFF == ord('c'):
                # Save temp file
                if self.temp_capture_file:  # Remove old temp if any
                    try:
                        os.remove(self.temp_capture_file)
                    except:
                        pass
                temp_file = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
                cv2.imwrite(temp_file.name, frame)
                self.temp_capture_file = temp_file.name
                cap.release()
                cv2.destroyAllWindows()
                self.process_image(self.temp_capture_file)
                break
            elif key & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                break

    def process_image(self, image_path):
        self.update_status("Processing image...")
        self.display_image(image_path)

        phone_number = self.find_match(image_path, self.encoded_dataset)

        if phone_number:
            self.result_label.config(text=f"Matching mobile number: {phone_number}", fg="green")
        else:
            self.result_label.config(text="No match found.", fg="red")

    def find_match(self, selected_image_path, encoded_dataset, tolerance=0.6):
        try:
            img = face_recognition.load_image_file(selected_image_path)
            img_encodings = face_recognition.face_encodings(img)
            if not img_encodings:
                messagebox.showinfo("Info", "No face found in the selected image.")
                return None
            match_encoding = np.array(img_encodings[0])

            for encoding, mobile_num in encoded_dataset:
                matches = face_recognition.compare_faces([encoding], match_encoding, tolerance=tolerance)
                if matches[0]:
                    return mobile_num
            return None
        except Exception as e:
            messagebox.showerror("Error", f"Error processing image: {e}")
            return None

    def display_image(self, image_path):
        pil_img = Image.open(image_path)
        pil_img = pil_img.resize((250, 250), Image.LANCZOS)  # Updated for latest Pillow
        tk_img = ImageTk.PhotoImage(pil_img)
        self.image_label.config(image=tk_img)
        self.image_label.image = tk_img  # Keep reference

    def update_status(self, message):
        self.result_label.config(text=message, fg="blue")
        self.master.update_idletasks()

    def on_closing(self):
        # Clean up temp camera capture file if exists
        if self.temp_capture_file and os.path.exists(self.temp_capture_file):
            try:
                os.remove(self.temp_capture_file)
            except:
                pass
        self.master.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRecognitionApp(root, dataset_folder="./dataImages", csv_file="./dataset.csv")
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
