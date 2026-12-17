
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =========================================
# 1. PROJECT PATHS
# =========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset", "IDRiD")
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "visionsakhi_efficientnet_finetuned.keras"
)


MODEL_DIR = os.path.join(BASE_DIR, "models")

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

# =========================================
# 2. FIND TEST CSV AND TEST IMAGE FOLDER
# =========================================

def find_file(keyword):

    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if (
                keyword.lower() in file.lower()
                and file.lower().endswith(".csv")
            ):
                return os.path.join(root, file)

    return None


def find_folder(keyword):

    for root, dirs, files in os.walk(DATASET_DIR):
        if keyword.lower() in os.path.basename(root).lower():
            return root

    return None


test_csv = find_file("Testing Labels")
test_folder = find_folder("Testing Set")

if not test_csv or not test_folder:
    raise FileNotFoundError(
        "Testing CSV or Testing Set folder not found!"
    )

print("Testing CSV:", test_csv)
print("Testing folder:", test_folder)

# =========================================
# 3. LOAD TEST LABELS
# =========================================

df = pd.read_csv(test_csv)
df.columns = df.columns.str.strip()

df = df[
    ["Image name", "Retinopathy grade"]
].dropna().copy()

df["Image name"] = df["Image name"].astype(str).str.strip()

df["Retinopathy grade"] = pd.to_numeric(
    df["Retinopathy grade"],
    errors="raise"
).astype(int)

if not df["Retinopathy grade"].isin(range(5)).all():
    raise ValueError("Invalid test grade found!")

print("\nTesting label distribution:")
print(df["Retinopathy grade"].value_counts().sort_index())

# =========================================
# 4. FIND IMAGE PATH
# =========================================

def get_image_path(folder, image_name):

    extensions = [".jpg", ".jpeg", ".png", ".tif", ".tiff"]

    if os.path.splitext(image_name)[1]:
        possible_names = [image_name]
    else:
        possible_names = [
            image_name + ext for ext in extensions
        ]

    for name in possible_names:
        path = os.path.join(folder, name)

        if os.path.isfile(path):
            return path

    return None

# =========================================
# 5. LOAD AND PREPROCESS TEST IMAGES
# =========================================

images = []
true_labels = []
missing = []

print("\nLoading testing images...")

for index, (_, row) in enumerate(df.iterrows(), start=1):

    image_name = row["Image name"]
    grade = row["Retinopathy grade"]

    image_path = get_image_path(test_folder, image_name)

    if image_path is None:
        missing.append(image_name)
        continue

    try:

        with Image.open(image_path) as img:

            img = img.convert("RGB")

            img = img.resize(
                IMAGE_SIZE,
                Image.Resampling.LANCZOS
            )

            image_array = np.asarray(
                img, dtype=np.float32
            )

        images.append(image_array)
        true_labels.append(grade)

    except Exception as error:

        print("Error:", image_name, error)
        missing.append(image_name)

    if index % 20 == 0 or index == len(df):
        print(f"Processed {index}/{len(df)} images")

if missing:
    print("\nMissing or unreadable images:", missing)

if not images:
    raise ValueError("No test images were loaded!")

X_test = np.asarray(images, dtype=np.float32)
y_test = np.asarray(true_labels, dtype=np.int32)

print("\nTesting images loaded:", len(X_test))
print("Image shape:", X_test.shape)

# =========================================
# 6. LOAD TRAINED MODEL
# =========================================

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found: " + MODEL_PATH
    )

print("\nLoading trained EfficientNetB0 model...")

model = tf.keras.models.load_model(MODEL_PATH)

# =========================================
# 7. EVALUATE MODEL
# =========================================

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n===== TEST RESULTS =====")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# =========================================
# 8. GENERATE PREDICTIONS
# =========================================

probabilities = model.predict(
    X_test,
    batch_size=16,
    verbose=1
)

predicted_labels = np.argmax(
    probabilities,
    axis=1
)

# =========================================
# 9. CLASSIFICATION REPORT
# =========================================

report = classification_report(
    y_test,
    predicted_labels,
    labels=[0, 1, 2, 3, 4],
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\n===== CLASSIFICATION REPORT =====")
print(report)

report_dict = classification_report(
    y_test,
    predicted_labels,
    labels=[0, 1, 2, 3, 4],
    target_names=CLASS_NAMES,
    zero_division=0,
    output_dict=True
)

pd.DataFrame(report_dict).transpose().to_csv(
    os.path.join(MODEL_DIR, "classification_report.csv")
)

# =========================================
# 10. CONFUSION MATRIX
# =========================================

cm = confusion_matrix(
    y_test,
    predicted_labels,
    labels=[0, 1, 2, 3, 4]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

fig, ax = plt.subplots(figsize=(10, 8))

display.plot(
    cmap="Blues",
    values_format="d",
    ax=ax,
    xticks_rotation=30
)

plt.title("VisionSakhi AI - Confusion Matrix")
plt.tight_layout()

confusion_path = os.path.join(
    MODEL_DIR, "confusion_matrix.png"
)

plt.savefig(confusion_path, dpi=150)
plt.show()

# =========================================
# 11. SAVE PREDICTIONS
# =========================================

results_df = pd.DataFrame({
    "Actual Grade": y_test,
    "Predicted Grade": predicted_labels,
    "Prediction Confidence": np.max(probabilities, axis=1)
})

results_df.to_csv(
    os.path.join(MODEL_DIR, "test_predictions.csv"),
    index=False
)

print("\n===== EVALUATION COMPLETED =====")
print("Classification report saved.")
print("Confusion matrix saved at:", confusion_path)
print("Predictions saved.")
