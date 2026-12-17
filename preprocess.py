
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# =========================================
# 1. PROJECT PATHS
# =========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(
    BASE_DIR, "dataset", "IDRiD"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "static")

IMAGE_SIZE = (224, 224)

# =========================================
# 2. FIND DATASET FILES AND IMAGE FOLDERS
# =========================================

def find_file(keyword):

    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if keyword.lower() in file.lower():
                if file.lower().endswith(".csv"):
                    return os.path.join(root, file)

    return None


def find_folder(keyword):

    for root, dirs, files in os.walk(DATASET_DIR):
        if keyword.lower() in os.path.basename(root).lower():
            return root

    return None


train_csv = find_file("Training Labels")
test_csv = find_file("Testing Labels")

train_folder = find_folder("Training Set")
test_folder = find_folder("Testing Set")

if not all([train_csv, test_csv, train_folder, test_folder]):
    raise FileNotFoundError(
        "Dataset CSV files or image folders not found!"
    )

# =========================================
# 3. LOAD LABELS
# =========================================

def load_labels(csv_path):

    df = pd.read_csv(csv_path)

    df.columns = df.columns.str.strip()

    df = df[
        ["Image name", "Retinopathy grade"]
    ].copy()

    df = df.dropna(
        subset=["Image name", "Retinopathy grade"]
    )

    df["Image name"] = df["Image name"].astype(str).str.strip()

    df["Retinopathy grade"] = pd.to_numeric(
        df["Retinopathy grade"],
        errors="raise"
    )

    if not df["Retinopathy grade"].isin(range(5)).all():
        raise ValueError("Invalid disease grade found!")

    df["Retinopathy grade"] = (
        df["Retinopathy grade"].astype(int)
    )

    return df


train_df = load_labels(train_csv)
test_df = load_labels(test_csv)

# =========================================
# 4. FIND IMAGE PATH
# =========================================

def get_image_path(folder, image_name):

    extensions = [".jpg", ".jpeg", ".png", ".tif", ".tiff"]

    image_name = image_name.strip()

    possible_names = (
        [image_name]
        if os.path.splitext(image_name)[1]
        else [image_name + ext for ext in extensions]
    )

    for name in possible_names:

        path = os.path.join(folder, name)

        if os.path.isfile(path):
            return path

    return None



# =========================================
# 5. LOAD AND RESIZE IMAGE
#    PRESERVING ASPECT RATIO
# =========================================

def preprocess_image(image_path):

    with Image.open(image_path) as img:

        # Convert image to RGB
        img = img.convert("RGB")

        # Maintain original aspect ratio
        img.thumbnail(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        # Create a square black background
        new_img = Image.new(
            "RGB",
            IMAGE_SIZE,
            (0, 0, 0)
        )

        # Calculate position to center image
        x = (IMAGE_SIZE[0] - img.width) // 2
        y = (IMAGE_SIZE[1] - img.height) // 2

        # Place resized image at the center
        new_img.paste(img, (x, y))

        # Convert to NumPy array
        image_array = np.asarray(
            new_img,
            dtype=np.float32
        )

    return image_array



# =========================================
# 6. CHECK AND PREPARE IMAGES
# =========================================

def prepare_dataset(df, folder, dataset_name):

    images = []
    labels = []
    missing = []

    for _, row in df.iterrows():

        image_name = row["Image name"]
        grade = row["Retinopathy grade"]

        image_path = get_image_path(
            folder, image_name
        )

        if image_path is None:
            missing.append(image_name)
            continue

        try:

            image = preprocess_image(image_path)

            images.append(image)
            labels.append(grade)

        except Exception as error:

            print("Error:", image_name, error)
            missing.append(image_name)

    print(f"\n{dataset_name} RESULTS")
    print("Successfully processed:", len(images))
    print("Missing or unreadable:", len(missing))

    if missing:
        print("Problematic images:", missing[:10])

    return images, labels


X_train, y_train = prepare_dataset(
    train_df, train_folder, "TRAINING"
)

X_test, y_test = prepare_dataset(
    test_df, test_folder, "TESTING"
)

# =========================================
# 7. DISPLAY ORIGINAL AND RESIZED IMAGES
# =========================================

print("\nDISPLAYING PREPROCESSED IMAGES")

fig, axes = plt.subplots(
    5, 2, figsize=(10, 20)
)

for i in range(min(5, len(train_df))):

    image_name = train_df.iloc[i]["Image name"]

    image_path = get_image_path(
        train_folder, image_name
    )

    if image_path is None:
        continue

    with Image.open(image_path) as img:
        original = img.convert("RGB").copy()

    resized = preprocess_image(image_path)

    grade = train_df.iloc[i]["Retinopathy grade"]

    axes[i, 0].imshow(original)
    axes[i, 0].set_title(
        f"Original - Grade {grade}"
    )

    axes[i, 1].imshow(resized.astype(np.uint8))
    axes[i, 1].set_title(
        "Resized - 224 x 224"
    )

    axes[i, 0].axis("off")
    axes[i, 1].axis("off")

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "preprocessed_samples.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# =========================================
# 8. FINAL INFORMATION
# =========================================

print("\n===== PREPROCESSING COMPLETED =====")

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

print("Image size:", IMAGE_SIZE)
print("Image array shape:",
      X_train[0].shape if X_train else "No images")

print("Preview saved at:", output_path)
