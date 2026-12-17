
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

# =========================================
# 1. SETTINGS
# =========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(
    BASE_DIR, "dataset", "IDRiD"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

IMAGE_SIZE = (224, 224)
NUM_CLASSES = 5
BATCH_SIZE = 16
EPOCHS = 20
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================================
# 2. FIND DATASET FILES AND FOLDERS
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

        folder_name = os.path.basename(root).strip().lower()

        if keyword.lower() in folder_name:
            return root

    return None


print("\nChecking dataset location...")
print("Dataset directory:", DATASET_DIR)
print("Dataset directory exists:", os.path.isdir(DATASET_DIR))

train_csv = find_file("Training Labels")
train_folder = find_folder("Training Set")

print("Training CSV found:", train_csv)
print("Training folder found:", train_folder)

if not train_csv or not train_folder:

    print("\nAvailable folders and CSV files:")

    for root, dirs, files in os.walk(DATASET_DIR):

        print("\nFolder:", root)

        for file in files:

            if file.lower().endswith(".csv"):
                print("CSV:", file)

    raise FileNotFoundError(
        "Training CSV or Training Set folder not found. "
        "Check the paths printed above."
    )




train_csv = find_file("Training Labels")
train_folder = find_folder("Training Set")

if not train_csv or not train_folder:
    raise FileNotFoundError(
        "Training CSV or Training Set folder not found!"
    )

print("Training CSV:", train_csv)
print("Training folder:", train_folder)

# =========================================
# 3. LOAD TRAINING LABELS
# =========================================

df = pd.read_csv(train_csv)
df.columns = df.columns.str.strip()

df = df[
    ["Image name", "Retinopathy grade"]
].dropna().copy()

df["Image name"] = df["Image name"].astype(str).str.strip()

df["Retinopathy grade"] = pd.to_numeric(
    df["Retinopathy grade"],
    errors="raise"
).astype(int)

if not df["Retinopathy grade"].isin(range(NUM_CLASSES)).all():
    raise ValueError("Invalid DR grade found!")

print("\nTraining label distribution:")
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
# 5. LOAD AND PREPROCESS IMAGES
# =========================================

def load_training_images():

    images = []
    labels = []
    missing = []

    for _, row in df.iterrows():

        image_name = row["Image name"]
        grade = row["Retinopathy grade"]

        image_path = get_image_path(
            train_folder, image_name
        )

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
            labels.append(grade)

        except Exception as error:

            print("Could not read:", image_name, error)
            missing.append(image_name)

    print("\nImage loading completed")
    print("Successfully loaded:", len(images))
    print("Missing or unreadable:", len(missing))

    if missing:
        print("First missing images:", missing[:10])

    if not images:
        raise ValueError("No training images were loaded!")

    return np.array(images, dtype=np.float32), np.array(
        labels, dtype=np.int32
    )


X, y = load_training_images()

print("Image array shape:", X.shape)
print("Label array shape:", y.shape)

# =========================================
# 6. SPLIT TRAINING AND VALIDATION DATA
# =========================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

print("\nDataset split:")
print("Training images:", len(X_train))
print("Validation images:", len(X_val))

# =========================================
# 7. CALCULATE CLASS WEIGHTS
# =========================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

print("\nClass weights:")
print(class_weights)

# =========================================
# 8. CREATE TENSORFLOW DATASETS
# =========================================

train_ds = tf.data.Dataset.from_tensor_slices(
    (X_train, y_train)
)

train_ds = train_ds.shuffle(
    buffer_size=len(X_train),
    seed=SEED
).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices(
    (X_val, y_val)
)

val_ds = val_ds.batch(
    BATCH_SIZE
).prefetch(tf.data.AUTOTUNE)

# =========================================
# 9. BUILD EFFICIENTNETB0 MODEL
# =========================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.10)
], name="data_augmentation")

base_model = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers initially
base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

# EfficientNetB0 includes its own input rescaling
x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.30)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# =========================================
# 10. COMPILE MODEL
# =========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================================
# 11. CALLBACKS
# =========================================

model_path = os.path.join(
    MODEL_DIR,
    "visionsakhi_efficientnet.keras"
)

callbacks = [

    ModelCheckpoint(
        model_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=3,
        verbose=1
    )
]

# =========================================
# 12. TRAIN MODEL
# =========================================

print("\nStarting EfficientNetB0 training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =========================================
# 13. FINE-TUNE EFFICIENTNETB0
# =========================================

print("\n=========================================")
print("STARTING EFFICIENTNETB0 FINE-TUNING")
print("=========================================")

# Unfreeze the EfficientNetB0 base model
base_model.trainable = True

# First freeze all layers
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze only the last 30 layers
# Keep Batch Normalization layers frozen
for layer in base_model.layers[-30:]:

    if not isinstance(layer, layers.BatchNormalization):
        layer.trainable = True

print("\nTrainable layers:")
for layer in base_model.layers[-30:]:
    if layer.trainable:
        print(layer.name)

# Compile again with a very low learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Save fine-tuned model separately
finetuned_model_path = os.path.join(
    MODEL_DIR,
    "visionsakhi_efficientnet_finetuned.keras"
)

# Fine-tuning callbacks
fine_tune_callbacks = [

    ModelCheckpoint(
        finetuned_model_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.0000001,
        verbose=1
    )
]

# Fine-tuning for up to 15 epochs
print("\nStarting fine-tuning...")

fine_tune_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    class_weight=class_weights,
    callbacks=fine_tune_callbacks
)

# Save fine-tuning history
fine_tune_history_df = pd.DataFrame(
    fine_tune_history.history
)

fine_tune_history_path = os.path.join(
    MODEL_DIR,
    "fine_tuning_history.csv"
)

fine_tune_history_df.to_csv(
    fine_tune_history_path,
    index=False
)

# Load the best fine-tuned checkpoint
print("\nLoading best fine-tuned model...")

finetuned_model = tf.keras.models.load_model(
    finetuned_model_path
)

# Evaluate on validation data only
val_loss, val_accuracy = finetuned_model.evaluate(
    val_ds,
    verbose=1
)

print("\n===== FINE-TUNING RESULTS =====")
print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
print(f"Validation Loss: {val_loss:.4f}")

print("\nFine-tuned model saved at:")
print(finetuned_model_path)

print("\nFine-tuning history saved at:")
print(fine_tune_history_path)

# =========================================
# 13. SAVE TRAINING HISTORY
# =========================================

history_df = pd.DataFrame(history.history)

history_path = os.path.join(
    MODEL_DIR,
    "training_history.csv"
)

history_df.to_csv(history_path, index=False)

print("\n===== TRAINING COMPLETED =====")
print("Best model saved at:", model_path)
print("Training history saved at:", history_path)
