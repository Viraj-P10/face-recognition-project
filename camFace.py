import face_recognition
import tkinter as tk
from tkinter import filedialog, messagebox
import csv
import os
import numpy as np
import cv2  # OpenCV for camera capture
import tempfile


def load_dataset(csv_file, dataset_folder):
    """
    Load dataset entries from CSV and build image paths and mobile numbers.
    """
    entries = []
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = os.path.join(dataset_folder, row['image_filename'])
            entries.append((img_path, row['mobile_number']))
    return entries


def compute_encodings(entries):
    """
    Compute face encodings from images in the dataset.
    """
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


def select_image():
    """
    Open file dialog for image selection.
    """
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title='Select an image',
        filetypes=[('Image Files', '*.png *.jpg *.jpeg')]
    )
    return file_path


def capture_image_from_camera():
    """
    Open the camera, capture a photo, save it to a temporary file and return the path.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return None

    print("Press 'c' to capture the image or 'q' to quit the camera.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera")
            break

        cv2.imshow('Camera - Press c to capture', frame)
        key = cv2.waitKey(1)
        if key & 0xFF == ord('c'):
            # Save captured frame to temp file
            temp_file = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
            cv2.imwrite(temp_file.name, frame)
            print(f"Image captured and saved as {temp_file.name}")
            cap.release()
            cv2.destroyAllWindows()
            return temp_file.name
        elif key & 0xFF == ord('q'):
            print("Camera capture cancelled by user.")
            break

    cap.release()
    cv2.destroyAllWindows()
    return None


def find_match(selected_image_path, encoded_dataset, tolerance=0.6):
    """
    Compare face encoding of selected image with dataset encodings.
    """
    try:
        img = face_recognition.load_image_file(selected_image_path)
        img_encodings = face_recognition.face_encodings(img)
        if not img_encodings:
            print("No face found in the selected image.")
            return None
        match_encoding = np.array(img_encodings[0])

        for encoding, mobile_num in encoded_dataset:
            matches = face_recognition.compare_faces([encoding], match_encoding, tolerance=tolerance)
            if matches[0]:
                return mobile_num
        return None
    except Exception as e:
        print(f"Error processing selected image: {e}")
        return None


def main():
    dataset_folder = "./dataImages"
    csv_file = "./dataset.csv"

    print("Loading dataset and computing face encodings...")
    entries = load_dataset(csv_file, dataset_folder)
    encoded_dataset = compute_encodings(entries)

    while True:
        print("\nChoose an option:")
        print("1. Select image from file")
        print("2. Capture image from camera")
        print("3. Exit")
        choice = input("Enter your choice (1/2/3): ").strip()

        if choice == '1':
            selected_path = select_image()
            if not selected_path:
                print("No image selected, try again.")
                continue
        elif choice == '2':
            selected_path = capture_image_from_camera()
            if not selected_path:
                print("No image captured, try again.")
                continue
        elif choice == '3':
            print("Exiting program.")
            break
        else:
            print("Invalid choice, please select again.")
            continue

        print("Searching for match...")
        phone_number = find_match(selected_path, encoded_dataset)

        if phone_number:
            print(f"Matching mobile number is: {phone_number}")
        else:
            print("No match found.")

        # If image captured from camera, delete temp file after use
        if choice == '2' and selected_path:
            try:
                os.remove(selected_path)
            except Exception as e:
                print(f"Could not delete temporary capture file: {e}")


if __name__ == "__main__":
    main()
