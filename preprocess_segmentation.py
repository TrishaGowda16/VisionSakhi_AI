

print("VISIONSAKHI SEGMENTATION PREPROCESSING STARTED")
print("Python file location:", __file__)

import os
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

# =========================================
# 1. PROJECT PATHS
# =========================================

BASE_DIR = Path(__file__).resolve().parent

SEGMENTATION_DIR = (
    BASE_DIR / "dataset" / "IDRiD" / "Segmentation"
)
print("Segmentation folder:", SEGMENTATION_DIR)
print("Segmentation folder exists:", SEGMENTATION_DIR.exists())

IMAGE_SIZE = (224, 224)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# =========================================
# 2. FIND IMAGE AND MASK FOLDERS
# =========================================

TRAIN_IMAGE_DIR = (
    SEGMENTATION_DIR / "1. Original Images" / "a. Training Set"
)

TEST_IMAGE_DIR = (
    SEGMENTATION_DIR / "1. Original Images" / "b. Testing Set"
)

TRAIN_MASK_DIR = (
    SEGMENTATION_DIR / "2. All Segmentation Groundtruths"
    / "a. Training Set"
)

TEST_MASK_DIR = (
    SEGMENTATION_DIR / "2. All Segmentation Groundtruths"
    / "b. Testing Set"
)

# =========================================
# 3. MASK CATEGORY KEYWORDS
# =========================================

MASK_CATEGORIES = {
    "MA": ["microaneurysms", "microaneurysm"],
    "HE": ["haemorrhages", "hemorrhages", "haemorrhage", "hemorrhage"],
    "EX": ["hard exudates", "hard_exudates"],
    "SE": ["soft exudates", "soft_exudates"]
}

# =========================================
# 4. GET ORIGINAL IMAGES
# =========================================

def get_images(folder):

    if not folder.exists():
        print("Folder not found:", folder)
        return []

    return sorted([
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ])


# =========================================
# 5. FIND MASKS
# =========================================

def get_masks(folder, keywords):

    if not folder.exists():
        print("Mask folder not found:", folder)
        return []

    return sorted([
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".tif", ".tiff", ".png"}
        and any(k in str(p.parent).lower() for k in keywords)
    ])


# =========================================
# 6. CHECK TRAINING / TESTING DATA
# =========================================

def check_dataset(name, image_dir, mask_dir):

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    images = get_images(image_dir)

    print("Original images found:", len(images))

    masks_by_category = {}

    for category, keywords in MASK_CATEGORIES.items():

        masks = get_masks(mask_dir, keywords)

        masks_by_category[category] = masks

        print(category, "masks found:", len(masks))

    # Compare IDs using filename stems
    def image_id(path):
        return path.stem.lower()

    image_ids = {image_id(p) for p in images}

    for category, masks in masks_by_category.items():

        mask_ids = set()

        for mask in masks:
            stem = mask.stem.lower()

            # Remove lesion suffix, e.g. _ma
            for suffix in ["_ma", "_he", "_ex", "_se"]:
                if stem.endswith(suffix):
                    stem = stem[:-len(suffix)]
                    break

            mask_ids.add(stem)

        missing = image_ids - mask_ids

        print(
            category,
            "images without matching masks:",
            len(missing)
        )

        if missing:
            print("Examples:", list(sorted(missing))[:5])

    # Check dimensions of one sample
    if images:
        with Image.open(images[0]) as img:
            print("Sample image dimensions:", img.size)

    for category, masks in masks_by_category.items():
        if masks:
            with Image.open(masks[0]) as mask:
                print(
                    category,
                    "sample mask dimensions:",
                    mask.size,
                    "mode:",
                    mask.mode
                )


# =========================================
# 7. RUN CHECKS
# =========================================

check_dataset(
    "SEGMENTATION TRAINING DATA",
    TRAIN_IMAGE_DIR,
    TRAIN_MASK_DIR
)

check_dataset(
    "SEGMENTATION TESTING DATA",
    TEST_IMAGE_DIR,
    TEST_MASK_DIR
)

# =========================================
# 8. INSPECT MASK PIXEL VALUES
# =========================================

def inspect_masks(name, mask_dir):

    print("\n", "=" * 50)
    print("MASK PIXEL INSPECTION:", name)
    print("=" * 50)

    for category, keywords in MASK_CATEGORIES.items():

        masks = get_masks(mask_dir, keywords)

        if not masks:
            continue

        sample_mask = masks[0]

        with Image.open(sample_mask) as mask:
            mask_array = np.array(mask)

        values, counts = np.unique(
            mask_array,
            return_counts=True
        )

        print("\nCategory:", category)
        print("Sample file:", sample_mask.name)
        print("Unique pixel values:", values)
        print("Pixel counts:", counts)


inspect_masks("TRAINING", TRAIN_MASK_DIR)
inspect_masks("TESTING", TEST_MASK_DIR)