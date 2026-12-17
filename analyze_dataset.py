
import os
import pandas as pd
import matplotlib.pyplot as plt

# =====================================
# 1. PROJECT PATH
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(
    BASE_DIR, "dataset", "IDRiD"
)

# =====================================
# 2. FIND DATASET FILES
# =====================================

def find_file(filename_part):
    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if filename_part.lower() in file.lower():
                return os.path.join(root, file)
    return None


def find_image_folder(folder_part):
    for root, dirs, files in os.walk(DATASET_DIR):
        if folder_part.lower() in os.path.basename(root).lower():
            return root
    return None


train_csv = find_file("Training Labels.csv")
test_csv = find_file("Testing Labels.csv")

train_folder = find_image_folder("Training Set")
test_folder = find_image_folder("Testing Set")

# =====================================
# 3. CHECK FILES
# =====================================

if not all([train_csv, test_csv, train_folder, test_folder]):
    print("ERROR: Some dataset files or folders are missing.")
    print("Training CSV:", train_csv)
    print("Testing CSV:", test_csv)
    print("Training folder:", train_folder)
    print("Testing folder:", test_folder)
    raise SystemExit

print("\n===== DATASET ANALYSIS =====")

# =====================================
# 4. LOAD AND CLEAN CSV
# =====================================

def load_labels(csv_path):

    df = pd.read_csv(csv_path)

    # Ignore extra unnamed columns
    df = df.iloc[:, :3].copy()

    # Remove extra spaces in column names
    df.columns = df.columns.str.strip()

    # Standardize column names
    df.columns = [
        "Image name",
        "Retinopathy grade",
        "Risk of macular edema"
    ]

    # Remove missing image names and grades
    df = df.dropna(subset=[
        "Image name",
        "Retinopathy grade"
    ])

    # Convert grades to integers
    df["Retinopathy grade"] = pd.to_numeric(
        df["Retinopathy grade"],
        errors="coerce"
    )

    df = df.dropna(subset=["Retinopathy grade"])

    df["Retinopathy grade"] = (
        df["Retinopathy grade"].astype(int)
    )

    return df


train_df = load_labels(train_csv)
test_df = load_labels(test_csv)

# =====================================
# 5. DISPLAY DATA INFORMATION
# =====================================

print("\nTRAINING DATA")
print("Total labels:", len(train_df))
print(train_df.head())

print("\nTESTING DATA")
print("Total labels:", len(test_df))
print(test_df.head())

# =====================================
# 6. CHECK DISEASE GRADES
# =====================================

grade_names = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}

print("\nTRAINING GRADE DISTRIBUTION")

train_counts = train_df["Retinopathy grade"].value_counts()

for grade in range(5):
    print(
        grade,
        grade_names[grade],
        ":",
        train_counts.get(grade, 0)
    )

print("\nTESTING GRADE DISTRIBUTION")

test_counts = test_df["Retinopathy grade"].value_counts()

for grade in range(5):
    print(
        grade,
        grade_names[grade],
        ":",
        test_counts.get(grade, 0)
    )

# =====================================
# 7. CHECK IMAGE MATCHING
# =====================================

def check_images(df, folder):

    available_images = {
        f.lower()
        for f in os.listdir(folder)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png", ".tif", ".tiff")
        )
    }

    missing = []

    for name in df["Image name"]:
        image_name = str(name).strip()

        if not image_name.lower().endswith(
            (".jpg", ".jpeg", ".png", ".tif", ".tiff")
        ):
            image_name += ".jpg"

        if image_name.lower() not in available_images:
            missing.append(image_name)

    print("\nImage matching results")
    print("Labels:", len(df))
    print("Available images:", len(available_images))
    print("Missing images:", len(missing))

    if missing:
        print("Missing image examples:", missing[:10])
    else:
        print("All labeled images were found!")


print("\nTRAINING IMAGE CHECK")
check_images(train_df, train_folder)

print("\nTESTING IMAGE CHECK")
check_images(test_df, test_folder)

# =====================================
# 8. CHECK INVALID GRADES
# =====================================

for name, df in [
    ("Training", train_df),
    ("Testing", test_df)
]:
    invalid = df[
        ~df["Retinopathy grade"].isin(range(5))
    ]

    print(
        f"\n{name} invalid grades:",
        len(invalid)
    )

# =====================================
# 9. PLOT GRADE DISTRIBUTION
# =====================================

labels = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

train_values = [
    train_counts.get(i, 0) for i in range(5)
]

test_values = [
    test_counts.get(i, 0) for i in range(5)
]

x = range(5)

plt.figure(figsize=(10, 5))

plt.bar(
    x,
    train_values,
    width=0.4,
    label="Training"
)

plt.bar(
    [i + 0.4 for i in x],
    test_values,
    width=0.4,
    label="Testing"
)

plt.xticks(
    [i + 0.2 for i in x],
    labels,
    rotation=15
)

plt.xlabel("Disease Grade")
plt.ylabel("Number of Images")
plt.title("IDRiD Disease Grade Distribution")
plt.legend()
plt.tight_layout()

output_path = os.path.join(
    BASE_DIR,
    "static",
    "grade_distribution.png"
)

plt.savefig(output_path)
plt.show()

print("\nGraph saved at:", output_path)

print("\n===== ANALYSIS COMPLETED =====")
