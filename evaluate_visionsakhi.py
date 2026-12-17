
import os
import csv
import json
import numpy as np
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================
# VISIONSAKHI AI - MODEL EVALUATION
# Dataset: IDRiD
# ============================================================

BASE = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE, "models")

GRADE_IMAGE_DIR = os.path.join(
    BASE, "dataset", "IDRiD", "Disease Grading",
    "1. Original Images", "b. Testing Set"
)

GRADE_CSV = os.path.join(
    BASE, "dataset", "IDRiD", "Disease Grading",
    "2. Groundtruths",
    "b. IDRiD_Disease Grading_Testing Labels.csv"
)

SEG_IMAGE_DIR = os.path.join(
    BASE, "dataset", "IDRiD", "Segmentation",
    "1. Original Images", "b. Testing Set"
)

SEG_MASK_DIR = os.path.join(
    BASE, "dataset", "IDRiD", "Segmentation",
    "2. All Segmentation Groundtruths", "b. Testing Set"
)

OUTPUT_DIR = os.path.join(BASE, "evaluation_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

GRADE_MODEL_PATH = os.path.join(
    MODEL_DIR, "Disease_Grading_finetuned_best.keras"
)

MA_MODEL_PATH = os.path.join(MODEL_DIR, "MA_UNet_best.keras")
HE_MODEL_PATH = os.path.join(MODEL_DIR, "HE_UNet_best.keras")


# ============================================================
# GENERAL CLASSIFICATION METRICS
# ============================================================

def classification_metrics(y_true, y_pred, classes):

    cm = np.zeros((classes, classes), dtype=int)

    for actual, predicted in zip(y_true, y_pred):
        cm[int(actual), int(predicted)] += 1

    total = len(y_true)
    accuracy = np.trace(cm) / total if total else 0

    rows = []

    for c in range(classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        support = cm[c, :].sum()

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        rows.append({
            "class": c,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": int(support)
        })

    macro = {
        "precision": float(np.mean([r["precision"] for r in rows])),
        "recall": float(np.mean([r["recall"] for r in rows])),
        "f1_score": float(np.mean([r["f1_score"] for r in rows]))
    }

    weighted = {}

    for metric in ["precision", "recall", "f1_score"]:
        weighted[metric] = (
            sum(r[metric] * r["support"] for r in rows) / total
            if total else 0
        )

    return {
        "accuracy": float(accuracy),
        "macro": macro,
        "weighted": weighted,
        "per_class": rows,
        "confusion_matrix": cm.tolist()
    }


def save_classification_result(name, result):

    path = os.path.join(OUTPUT_DIR, name + ".txt")

    with open(path, "w", encoding="utf-8") as f:

        f.write(name.replace("_", " ").upper() + "\n")
        f.write("=" * 55 + "\n\n")

        f.write(f"Accuracy: {result['accuracy']:.6f}\n")
        f.write(f"Macro Precision: {result['macro']['precision']:.6f}\n")
        f.write(f"Macro Recall: {result['macro']['recall']:.6f}\n")
        f.write(f"Macro F1-score: {result['macro']['f1_score']:.6f}\n")

        f.write(
            f"Weighted Precision: {result['weighted']['precision']:.6f}\n"
        )
        f.write(
            f"Weighted Recall: {result['weighted']['recall']:.6f}\n"
        )
        f.write(
            f"Weighted F1-score: {result['weighted']['f1_score']:.6f}\n\n"
        )

        f.write("CLASS-WISE RESULTS\n")

        for row in result["per_class"]:
            f.write(
                f"Class {row['class']}: "
                f"Precision={row['precision']:.6f}, "
                f"Recall={row['recall']:.6f}, "
                f"F1={row['f1_score']:.6f}, "
                f"Support={row['support']}\n"
            )

        f.write("\nCONFUSION MATRIX\n")

        for row in result["confusion_matrix"]:
            f.write(",".join(map(str, row)) + "\n")

    with open(
        os.path.join(OUTPUT_DIR, name + "_confusion_matrix.csv"),
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)
        writer.writerows(result["confusion_matrix"])

    with open(
        os.path.join(OUTPUT_DIR, name + "_class_metrics.csv"),
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class", "precision", "recall", "f1_score", "support"
            ]
        )

        writer.writeheader()
        writer.writerows(result["per_class"])

    print(f"\n{name} evaluation saved.")


# ============================================================
# 1. DIABETIC RETINOPATHY GRADING + EDEMA
# ============================================================

def evaluate_grading():

    print("\nLoading DR grading model...")

    model = tf.keras.models.load_model(
        GRADE_MODEL_PATH,
        compile=False
    )

    print("Model output names:", model.output_names)

    actual_grade = []
    predicted_grade = []

    actual_edema = []
    predicted_edema = []

    image_predictions = []

    with open(GRADE_CSV, encoding="utf-8-sig", newline="") as f:

        reader = csv.DictReader(f)

        for row in reader:

            image_id = row["Image name"].strip()

            grade = int(row["Retinopathy grade"])

            edema = int(row["Risk of macular edema "].strip())

            image_path = os.path.join(
                GRADE_IMAGE_DIR, image_id + ".jpg"
            )

            if not os.path.exists(image_path):
                raise FileNotFoundError(image_path)

            image = Image.open(image_path).convert("RGB")
            image = image.resize((224, 224), Image.Resampling.LANCZOS)

            x = np.asarray(image, dtype=np.float32)
            x = preprocess_input(x)
            x = np.expand_dims(x, axis=0)

            output = model.predict(x, verbose=0)

            if isinstance(output, dict):
                grade_prob = output["dr_grade"][0]
                edema_prob = output["edema_risk"][0]

            elif isinstance(output, (list, tuple)):
                output_map = dict(zip(model.output_names, output))
                grade_prob = output_map["dr_grade"][0]
                edema_prob = output_map["edema_risk"][0]

            else:
                raise ValueError(
                    "Unexpected model output. Please check model outputs."
                )

            grade_prediction = int(np.argmax(grade_prob))
            edema_prediction = int(np.argmax(edema_prob))

            actual_grade.append(grade)
            predicted_grade.append(grade_prediction)

            actual_edema.append(edema)
            predicted_edema.append(edema_prediction)

            image_predictions.append([
                image_id,
                grade,
                grade_prediction,
                edema,
                edema_prediction
            ])

    grade_result = classification_metrics(
        actual_grade, predicted_grade, 5
    )

    edema_result = classification_metrics(
        actual_edema, predicted_edema, 3
    )

    save_classification_result("DR_GRADING", grade_result)
    save_classification_result("EDEMA_CLASSIFICATION", edema_result)

    with open(
        os.path.join(OUTPUT_DIR, "grading_predictions.csv"),
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Image",
            "Actual_DR_Grade",
            "Predicted_DR_Grade",
            "Actual_Edema",
            "Predicted_Edema"
        ])

        writer.writerows(image_predictions)

    return {
        "dr_grading": grade_result,
        "edema_classification": edema_result
    }


# ============================================================
# 2. MA / HE U-NET SEGMENTATION
# ============================================================

def evaluate_segmentation(model_path, lesion_name, mask_folder):

    print(f"\nLoading {lesion_name} segmentation model...")

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    tp_total = 0
    fp_total = 0
    fn_total = 0

    image_dice = []
    image_iou = []
    image_precision = []
    image_recall = []

    prediction_rows = []

    for filename in sorted(os.listdir(SEG_IMAGE_DIR)):

        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_id = os.path.splitext(filename)[0]

        image_path = os.path.join(SEG_IMAGE_DIR, filename)

        mask_path = os.path.join(
            SEG_MASK_DIR,
            mask_folder,
            image_id + "_" + lesion_name + ".tif"
        )

        if not os.path.exists(mask_path):
            print("Missing mask:", mask_path)
            continue

        # Original retinal image, same 512 preprocessing
        image = Image.open(image_path).convert("RGB")
        image = image.resize((512, 512), Image.Resampling.LANCZOS)

        x = np.asarray(image, dtype=np.float32) / 255.0
        x = np.expand_dims(x, axis=0)

        # Original ground-truth lesion mask
        mask = Image.open(mask_path).convert("L")
        mask = mask.resize((512, 512), Image.Resampling.NEAREST)

        ground_truth = np.asarray(mask) > 0

        # Model prediction
        prediction = model.predict(x, verbose=0)[0]

        if prediction.ndim == 3:
            prediction = prediction[:, :, 0]

        predicted_mask = prediction >= 0.5

        if predicted_mask.shape != ground_truth.shape:
            raise ValueError(
                f"Mask shape mismatch for {image_id}: "
                f"{predicted_mask.shape} vs {ground_truth.shape}"
            )

        tp = int(np.logical_and(predicted_mask, ground_truth).sum())
        fp = int(np.logical_and(predicted_mask, ~ground_truth).sum())
        fn = int(np.logical_and(~predicted_mask, ground_truth).sum())

        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0

        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0

        precision = tp / (tp + fp) if (tp + fp) else 0.0

        recall = tp / (tp + fn) if (tp + fn) else 0.0

        tp_total += tp
        fp_total += fp
        fn_total += fn

        image_dice.append(dice)
        image_iou.append(iou)
        image_precision.append(precision)
        image_recall.append(recall)

        prediction_rows.append([
            image_id, tp, fp, fn, dice, iou, precision, recall
        ])

        print(
            f"{image_id}: Dice={dice:.4f}, IoU={iou:.4f}"
        )

    if not image_dice:
        raise RuntimeError(
            f"No valid {lesion_name} image-mask pairs found."
        )

    global_dice = (
        2 * tp_total / (2 * tp_total + fp_total + fn_total)
        if (2 * tp_total + fp_total + fn_total) else 1.0
    )

    global_iou = (
        tp_total / (tp_total + fp_total + fn_total)
        if (tp_total + fp_total + fn_total) else 1.0
    )

    global_precision = (
        tp_total / (tp_total + fp_total)
        if (tp_total + fp_total) else 0.0
    )

    global_recall = (
        tp_total / (tp_total + fn_total)
        if (tp_total + fn_total) else 0.0
    )

    result = {
        "lesion": lesion_name,
        "images_evaluated": len(image_dice),
        "global_dice": global_dice,
        "global_iou": global_iou,
        "global_precision": global_precision,
        "global_recall": global_recall,
        "mean_image_dice": float(np.mean(image_dice)),
        "mean_image_iou": float(np.mean(image_iou)),
        "mean_image_precision": float(np.mean(image_precision)),
        "mean_image_recall": float(np.mean(image_recall)),
        "true_positive_pixels": tp_total,
        "false_positive_pixels": fp_total,
        "false_negative_pixels": fn_total
    }

    with open(
        os.path.join(OUTPUT_DIR, lesion_name + "_SEGMENTATION.txt"),
        "w"
    ) as f:

        f.write(lesion_name + " SEGMENTATION EVALUATION\n")
        f.write("=" * 50 + "\n\n")

        for key, value in result.items():
            f.write(f"{key}: {value}\n")

    with open(
        os.path.join(OUTPUT_DIR, lesion_name + "_per_image.csv"),
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Image", "TP", "FP", "FN",
            "Dice", "IoU", "Precision", "Recall"
        ])

        writer.writerows(prediction_rows)

    print(f"\n{lesion_name} RESULTS:")
    print(f"Images evaluated: {len(image_dice)}")
    print(f"Global Dice: {global_dice:.6f}")
    print(f"Global IoU: {global_iou:.6f}")
    print(f"Global Precision: {global_precision:.6f}")
    print(f"Global Recall: {global_recall:.6f}")
    print(f"Mean image Dice: {np.mean(image_dice):.6f}")
    print(f"Mean image IoU: {np.mean(image_iou):.6f}")

    return result


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n======================================")
    print(" VISIONSAKHI AI MODEL EVALUATION")
    print("======================================")

    required_paths = [
        GRADE_MODEL_PATH,
        MA_MODEL_PATH,
        HE_MODEL_PATH,
        GRADE_IMAGE_DIR,
        GRADE_CSV,
        SEG_IMAGE_DIR,
        SEG_MASK_DIR
    ]

    for path in required_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(
                "Required file/folder not found: " + path
            )

    all_results = {}

    print("\nSTEP 1: DR GRADING AND EDEMA EVALUATION")

    all_results.update(evaluate_grading())

    print("\nSTEP 2: MICROANEURYSM SEGMENTATION")

    all_results["MA"] = evaluate_segmentation(
        MA_MODEL_PATH,
        "MA",
        "1. Microaneurysms"
    )

    print("\nSTEP 3: HAEMORRHAGE SEGMENTATION")

    all_results["HE"] = evaluate_segmentation(
        HE_MODEL_PATH,
        "HE",
        "2. Haemorrhages"
    )

    json_path = os.path.join(
        OUTPUT_DIR, "all_evaluation_results.json"
    )

    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=4)

    print("\n======================================")
    print(" EVALUATION COMPLETED")
    print("======================================")

    print("\nResults saved inside:")
    print(OUTPUT_DIR)

    print("\nMain result files:")
    print("DR_GRADING.txt")
    print("EDEMA_CLASSIFICATION.txt")
    print("MA_SEGMENTATION.txt")
    print("HE_SEGMENTATION.txt")
    print("all_evaluation_results.json")
