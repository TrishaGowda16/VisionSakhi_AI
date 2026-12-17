print("VISIONSAKHI SCRIPT STARTED")
print("Python file is executing...")

import os
import numpy as np
from pathlib import Path
from PIL import Image

# =========================================
# 1. PROJECT PATHS
# =========================================

BASE_DIR = Path(__file__).resolve().parent

SEG_DIR = BASE_DIR / "dataset" / "IDRiD" / "Segmentation"

OUTPUT_DIR = BASE_DIR / "preprocessed_segmentation"

IMAGE_SIZE = (224, 224)

CATEGORIES = ["MA", "HE", "EX", "SE"]

IMAGE_DIRS = {
    "train": SEG_DIR / "1. Original Images" / "a. Training Set",
    "test": SEG_DIR / "1. Original Images" / "b. Testing Set"
}

MASK_DIRS = {
    "train": SEG_DIR / "2. All Segmentation Groundtruths" / "a. Training Set",
    "test": SEG_DIR / "2. All Segmentation Groundtruths" / "b. Testing Set"
}

# =========================================
# 2. FIND MASK FOLDERS
# =========================================

def find_category_folder(root, category):

    keywords = {
        "MA": ["microaneurysms", "microaneurysm"],
        "HE": ["haemorrhages", "hemorrhages", "haemorrhage", "hemorrhage"],
        "EX": ["hard exudates", "hard_exudates"],
        "SE": ["soft exudates", "soft_exudates"]
    }

    for path in root.rglob("*"):

        if path.is_dir():

            folder_name = path.name.lower()

            if any(k in folder_name for k in keywords[category]):
                return path

    return None


# =========================================
# 3. IMAGE ID
# =========================================

def get_image_id(path):

    return path.stem.lower()


# =========================================
# 4. FIND MASK FOR IMAGE
# =========================================

def find_mask(mask_folder, image_id, category):

    if mask_folder is None:
        return None

    for mask in mask_folder.rglob("*"):

        if not mask.is_file():
            continue

        if mask.suffix.lower() not in [".tif", ".tiff", ".png"]:
            continue

        stem = mask.stem.lower()

        if stem == image_id + "_" + category.lower():
            return mask

    return None


# =========================================
# 5. PROCESS DATASET
# =========================================

def process_split(split):

    print("\nProcessing:", split.upper())

    image_folder = IMAGE_DIRS[split]
    mask_root = MASK_DIRS[split]

    if not image_folder.exists() or not mask_root.exists():
        raise FileNotFoundError("Dataset folder missing!")

    image_output = OUTPUT_DIR / split / "images"
    image_output.mkdir(parents=True, exist_ok=True)

    category_folders = {}

    for category in CATEGORIES:

        category_folders[category] = find_category_folder(
            mask_root, category
        )

        if category_folders[category] is None:
            raise FileNotFoundError(
                f"Mask folder for {category} not found!"
            )

        (OUTPUT_DIR / split / "masks" / category).mkdir(
            parents=True, exist_ok=True
        )

    images = sorted([
        p for p in image_folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    success = 0

    for index, image_path in enumerate(images, start=1):

        image_id = get_image_id(image_path)

        try:

            # Process original image
            with Image.open(image_path) as img:

                img = img.convert("RGB")

                img = img.resize(
                    IMAGE_SIZE,
                    Image.Resampling.LANCZOS
                )

                image_array = np.asarray(
                    img, dtype=np.uint8
                )

            Image.fromarray(image_array).save(
                image_output / f"{image_id}.png"
            )

            # Process each available mask
            for category in CATEGORIES:

                mask_path = find_mask(
                    category_folders[category],
                    image_id,
                    category
                )

                if mask_path is None:
                    continue

                with Image.open(mask_path) as mask:

                    mask = mask.convert("L")

                    mask = mask.resize(
                        IMAGE_SIZE,
                        Image.Resampling.NEAREST
                    )

                    mask_array = np.asarray(mask)

                # Preserve binary values
                mask_array = (mask_array > 0).astype(np.uint8)

                Image.fromarray(mask_array).save(
                    OUTPUT_DIR / split / "masks" /
                    category / f"{image_id}.png"
                )

            success += 1

            if index % 10 == 0 or index == len(images):
                print(f"Processed {index}/{len(images)} images")

        except Exception as error:

            print("Error processing:", image_path.name, error)

    print("\nSuccessfully processed:", success)
    print("Total images:", len(images))


# =========================================
# 6. RUN PREPROCESSING
# =========================================

if __name__ == "__main__":

    print("VISIONSAKHI SEGMENTATION PREPROCESSING")

    process_split("train")
    process_split("test")

    print("\nPREPROCESSING COMPLETED!")
    print("Output folder:", OUTPUT_DIR)
