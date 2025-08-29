import face_recognition
import tkinter as tk
from tkinter import filedialog
import csv
import os
import numpy as np

# Load the dataset: returns list of (image_path, mobile_number)
def load_dataset(csv_file, dataset_folder):
    entries = []
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = os.path.join(dataset_folder, row['image_filename'])
            entries.append((img_path, row['mobile_number']))
    return entries

# Compute face encodings for all images in the dataset
def compute_encodings(entries):
    encoded = []
    for img_path, num in entries:
        img = face_recognition.load_image_file(img_path)
        encodings = face_recognition.face_encodings(img)
        if encodings:
            # Convert encodings to NumPy array to avoid errors
            encoded.append((np.array(encodings[0]), num))
    return encoded

# Let user select an image file
def select_image():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(title='Select an image')
    return file_path

# Find the matching phone number
def find_match(selected_image_path, encoded_dataset):
    img = face_recognition.load_image_file(selected_image_path)
    img_encodings = face_recognition.face_encodings(img)
    if not img_encodings:
        return None

    match_encoding = np.array(img_encodings[0])

    for encoding, mobile_num in encoded_dataset:
        matches = face_recognition.compare_faces([encoding], match_encoding)
        if matches[0]:
            return mobile_num
    return None

if __name__ == "__main__":
    dataset_folder = "./dataImages"        # Folder with dataset images
    csv_file = "./dataset.csv"             # CSV file with image_filename, mobile_number

    print("Loading dataset...")
    entries = load_dataset(csv_file, dataset_folder)
    encoded_dataset = compute_encodings(entries)

    print("Select an image to search...")
    selected_path = select_image()

    print("Searching for match...")
    phone_number = find_match(selected_path, encoded_dataset)

    if phone_number:
        print(f"Matching mobile number is: {phone_number}")
    else:
        print("No match found.")
