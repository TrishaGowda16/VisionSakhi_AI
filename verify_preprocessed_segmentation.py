
from pathlib import Path
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "preprocessed_segmentation"

CATEGORIES = ["MA", "HE", "EX", "SE"]

for split in ["train", "test"]:

    print("\n==============================")
    print("VERIFYING:", split.upper())
    print("==============================")

    image_dir = DATA_DIR / split / "images"

    images = list(image_dir.glob("*.png"))
    print("Processed images:", len(images))

    for category in CATEGORIES:

        mask_dir = DATA_DIR / split / "masks" / category
        masks = list(mask_dir.glob("*.png"))

        print("\nCategory:", category)
        print("Available masks:", len(masks))

        if masks:

            with Image.open(masks[0]) as img:
                arr = np.array(img)

            print("Image dimensions:", arr.shape)
            print("Unique values:", np.unique(arr))
            print("Lesion pixels:", np.count_nonzero(arr))
            print("Background pixels:", np.count_nonzero(arr == 0))

print("\nVERIFICATION COMPLETED!")
