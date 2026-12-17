
import os
import pandas as pd

# Main dataset location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "IDRiD"
)

print("\n===== VISIONSAKHI AI DATASET CHECK =====")

# Check dataset folder
if not os.path.exists(DATASET_DIR):
    print("ERROR: IDRiD dataset folder not found!")
    raise SystemExit

print("\nIDRiD dataset folder found!")

# Find image folders and count images
for root, dirs, files in os.walk(DATASET_DIR):

    image_files = [
        f for f in files
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png", ".tif", ".tiff")
        )
    ]

    if image_files:
        print(f"\nFolder: {root}")
        print(f"Number of images: {len(image_files)}")
        print("Sample images:", image_files[:5])

# Find CSV files and inspect them
csv_found = False

for root, dirs, files in os.walk(DATASET_DIR):

    for file in files:

        if file.lower().endswith(".csv"):

            csv_found = True
            csv_path = os.path.join(root, file)

            print("\nCSV FILE:", file)

            try:
                df = pd.read_csv(csv_path)

                print("Columns:", df.columns.tolist())
                print("\nFirst five rows:")
                print(df.head())

                print("\nTotal rows:", len(df))

            except Exception as e:
                print("Could not read CSV:", e)

if not csv_found:
    print("\nWARNING: No CSV files found!")

print("\n===== DATASET CHECK COMPLETED =====")
