
import os
import csv
from datasets import load_dataset

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Output folders
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset", "EyePACS")
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")

os.makedirs(IMAGE_DIR, exist_ok=True)

# Download only 100 images initially
LIMIT = 100

print("Connecting to EyePACS dataset...")

dataset = load_dataset(
    "bumbledeep/eyepacs",
    split="train",
    streaming=True
)

csv_path = os.path.join(OUTPUT_DIR, "labels.csv")

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)
    writer.writerow(["filename", "label_code", "label"])

    for index, sample in enumerate(dataset):

        if index >= LIMIT:
            break

        image = sample["image"].convert("RGB")

        filename = f"eyepacs_{index:05d}.jpg"
        image_path = os.path.join(IMAGE_DIR, filename)

        image.save(image_path, "JPEG", quality=95)

        writer.writerow([
            filename,
            sample["label_code"],
            sample["label"]
        ])

        if (index + 1) % 10 == 0:
            print(f"Downloaded {index + 1}/{LIMIT} images")

print("\nDownload completed!")
print("Images saved at:", IMAGE_DIR)
print("Labels saved at:", csv_path)
