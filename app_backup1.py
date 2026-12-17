import time
import traceback
import os
import uuid
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from functools import wraps

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, send_file

from chatbot import (
    get_chatbot_response,
    get_analysis_chatbot_response
)
from werkzeug.utils import secure_filename
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import Image as PDFImage

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from database import init_db, create_user, verify_user, get_db_connection


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")

os.makedirs(UPLOAD_DIR, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY", "visionsakhi-development-key-change-this"
)

# Initialize database
init_db()


# ---------------- LOAD AI MODELS ----------------

print("\n" + "=" * 55, flush=True)
print("       VISIONSAKHI AI - STARTING APPLICATION", flush=True)
print("=" * 55, flush=True)

print("[1/2] Loading disease grading and segmentation models...", flush=True)

ma_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "MA_UNet_best.keras"),
    compile=False
)

he_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "HE_UNet_best.keras"),
    compile=False
)


# Additional segmentation models: OD, SE and EX
# Newly trained models from Kaggle

od_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "OD_UNet_best.keras"),
    compile=False
)

se_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "SE_UNet_v2_best.keras"),
    compile=False
)

ex_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "EX_UNet_best.keras"),
    compile=False
)

# Verify model input and output dimensions
print("OD model input:", od_model.input_shape, flush=True)
print("SE model input:", se_model.input_shape, flush=True)
print("EX model input:", ex_model.input_shape, flush=True)

grading_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "Disease_Grading_finetuned_best.keras"),
    compile=False
)



print("[2/2] All 6 models loaded successfully!", flush=True)
print("-" * 55, flush=True)
print("STATUS: APPLICATION READY", flush=True)
print("Open your browser: http://127.0.0.1:5000", flush=True)
print("=" * 55 + "\n", flush=True)


GRADE_LABELS = [
    "No Diabetic Retinopathy",
    "Mild Non-Proliferative DR",
    "Moderate Non-Proliferative DR",
    "Severe Non-Proliferative DR",
    "Proliferative DR"
]


# ---------------- LOGIN PROTECTION ----------------

def login_required(route_function):
    @wraps(route_function)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return route_function(*args, **kwargs)
    return wrapper


# ---------------- IMAGE FUNCTIONS ----------------

def prepare_image(image_path, size):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((size, size))
    return np.array(image).astype("float32")



def create_overlay(image_array, prediction, threshold, output_path, lesion_type="MA"):

    # Prepare original retinal image
    original = Image.fromarray(
        image_array.astype("uint8")
    ).convert("RGB")

    original = original.resize((512, 512))

    base = np.array(original).astype("float32")

    # Extract model prediction probability map
    probability_map = prediction[0, :, :, 0]

    # Resize probability map if required
    if probability_map.shape != (512, 512):
        probability_image = Image.fromarray(
            probability_map.astype("float32")
        )
        probability_image = probability_image.resize(
            (512, 512),
            Image.Resampling.BILINEAR
        )
        probability_map = np.array(probability_image)

    # Apply threshold
    mask = probability_map >= threshold

    # Select lesion colour and minimum region size
    if lesion_type == "MA":
        lesion_color = np.array([255, 0, 0])
        box_color = (255, 30, 30)
        label_background = (150, 0, 0)
        min_area = 3
        label_prefix = "MA"
    else:
        lesion_color = np.array([255, 215, 0])
        box_color = (255, 215, 0)
        label_background = (150, 110, 0)
        min_area = 12
        label_prefix = "HE"

    # Create coloured prediction overlay
    overlay = base.copy()

    overlay[mask] = (
        0.55 * base[mask] +
        0.45 * lesion_color
    )

    output = Image.fromarray(
        np.clip(overlay, 0, 255).astype("uint8")
    )

    # Draw bounding boxes and labels
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()

    # Identify separate predicted regions
    labeled_mask, number_of_regions = ndimage.label(mask)

    region_number = 0

    for region_slice in ndimage.find_objects(labeled_mask):

        if region_slice is None:
            continue

        y_slice, x_slice = region_slice

        y1, y2 = y_slice.start, y_slice.stop
        x1, x2 = x_slice.start, x_slice.stop

        # Calculate region area
        region_area = np.sum(
            labeled_mask[y1:y2, x1:x2] ==
            labeled_mask[y1, x1]
        )

        # Ignore very small regions
        if region_area < min_area:
            continue

        # Ignore excessively large regions
        if region_area > (512 * 512 * 0.35):
            continue

        region_number += 1

        # Draw bounding rectangle
        draw.rectangle(
            [x1, y1, x2 - 1, y2 - 1],
            outline=box_color,
            width=2
        )

        # Create region label
        label = f"{label_prefix}{region_number}"

        # Position label above rectangle where possible
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        text_x = x1
        text_y = max(0, y1 - text_height - 6)

        # Label background
        draw.rectangle(
            [
                text_x,
                text_y,
                text_x + text_width + 6,
                text_y + text_height + 4
            ],
            fill=label_background
        )

        # Draw label
        draw.text(
            (text_x + 3, text_y + 2),
            label,
            fill=(255, 255, 255),
            font=font
        )

    # Save final visualization
    output.save(output_path)

    print(
        f"{label_prefix}: {region_number} candidate regions marked."
    )

    return region_number


# ---------------- ADDITIONAL SEGMENTATION HELPERS ----------------

# These thresholds are initial inference settings. Confirm them against the
# validation thresholds used when training/evaluating each corresponding model.
SEGMENTATION_THRESHOLDS = {
    "MA": 0.5,
    "HE": 0.3,
    "OD": 0.5,
    "SE": 0.5,
    "EX": 0.5
}

SEGMENTATION_COLORS = {
    "MA": (255, 0, 0),       # Red
    "HE": (255, 215, 0),     # Yellow
    "OD": (0, 87, 255),     # Blue
    "SE": (208, 0, 208),    # Magenta
    "EX": (0, 200, 83)      # Green
}


def prepare_segmentation_input(image_path, width, height):
    """Resize an uploaded fundus image to a model's required dimensions."""
    image = Image.open(image_path).convert("RGB")
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    image_array = np.asarray(image).astype("float32")
    return np.expand_dims(image_array / 255.0, axis=0)



def create_general_overlay(image_path, prediction, threshold, output_path,
                           lesion_type, lesion_color):
    """Create coloured overlays with labelled bounding boxes."""

    original = Image.open(image_path).convert("RGB")
    base = np.asarray(original).astype("float32")

    probability_map = np.asarray(
        prediction[0, :, :, 0], dtype="float32"
    )

    probability_image = Image.fromarray(probability_map, mode="F")
    probability_image = probability_image.resize(
        original.size,
        Image.Resampling.BILINEAR
    )

    probability_map = np.asarray(probability_image, dtype="float32")
    mask = probability_map >= threshold

    # Create coloured segmentation overlay
    overlay = base.copy()
    color = np.asarray(lesion_color, dtype="float32")
    overlay[mask] = (
        0.55 * base[mask] + 0.45 * color
    )

    output = Image.fromarray(
        np.clip(overlay, 0, 255).astype("uint8")
    )

    # Find separate detected regions
    import cv2

    binary_mask = mask.astype("uint8")

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    from PIL import ImageDraw

    draw = ImageDraw.Draw(output)

    box_width = max(2, min(original.size) // 250)
    min_area = 20
    region_count = 0

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if cv2.contourArea(contour) < min_area:
            continue

        region_count += 1

        # Draw rectangle around detected region
        draw.rectangle(
            [x, y, x + w, y + h],
            outline=tuple(int(v) for v in lesion_color),
            width=box_width
        )

        # Add region label
        label = f"{lesion_type}-{region_count}"

        text_bbox = draw.textbbox((0, 0), label)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        label_y = max(0, y - text_height - 8)

        draw.rectangle(
            [x, label_y, x + text_width + 8,
             label_y + text_height + 6],
            fill=tuple(int(v) for v in lesion_color)
        )

        draw.text(
            (x + 4, label_y + 2),
            label,
            fill=(255, 255, 255)
        )

    output.save(output_path)

    pixel_count = int(np.count_nonzero(mask))

    print(
        f"{lesion_type}: {region_count} regions marked, "
        f"{pixel_count} predicted mask pixels."
    )

    return pixel_count



def create_combined_overlay(image_path, predictions, output_path):
    """Combine all five segmentation predictions with labelled boxes."""

    original = Image.open(image_path).convert("RGB")
    base = np.asarray(original).astype("float32")
    combined = base.copy()

    # Minimum region sizes, matching the individual overlays
    min_areas = {
        "MA": 3,
        "HE": 12,
        "OD": 20,
        "SE": 20,
        "EX": 20
    }

    # Apply all five coloured segmentation masks
    for lesion_type, prediction in predictions.items():

        probability_map = np.asarray(
            prediction[0, :, :, 0],
            dtype="float32"
        )

        probability_image = Image.fromarray(
            probability_map,
            mode="F"
        )

        probability_image = probability_image.resize(
            original.size,
            Image.Resampling.BILINEAR
        )

        probability_map = np.asarray(
            probability_image,
            dtype="float32"
        )

        mask = probability_map >= SEGMENTATION_THRESHOLDS[lesion_type]

        color = np.asarray(
            SEGMENTATION_COLORS[lesion_type],
            dtype="float32"
        )

        combined[mask] = (
            0.55 * combined[mask] + 0.45 * color
        )

    output = Image.fromarray(
        np.clip(combined, 0, 255).astype("uint8")
    )

    # Draw bounding boxes and labels for all five models
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()

    for lesion_type, prediction in predictions.items():

        probability_map = np.asarray(
            prediction[0, :, :, 0],
            dtype="float32"
        )

        probability_image = Image.fromarray(
            probability_map,
            mode="F"
        )

        probability_image = probability_image.resize(
            original.size,
            Image.Resampling.BILINEAR
        )

        probability_map = np.asarray(
            probability_image,
            dtype="float32"
        )

        mask = probability_map >= SEGMENTATION_THRESHOLDS[lesion_type]

        labeled_mask, number_of_regions = ndimage.label(mask)

        region_number = 0

        box_color = SEGMENTATION_COLORS[lesion_type]

        for region_id, region_slice in enumerate(
            ndimage.find_objects(labeled_mask), start=1
        ):

            if region_slice is None:
                continue

            y_slice, x_slice = region_slice

            y1, y2 = y_slice.start, y_slice.stop
            x1, x2 = x_slice.start, x_slice.stop

            region_area = np.count_nonzero(
                labeled_mask[y1:y2, x1:x2] == region_id
            )

            if region_area < min_areas[lesion_type]:
                continue

            if region_area > (original.width * original.height * 0.35):
                continue

            region_number += 1

            # Draw bounding rectangle
            draw.rectangle(
                [x1, y1, x2 - 1, y2 - 1],
                outline=box_color,
                width=3
            )

            # Draw model-specific label
            label = f"{lesion_type}-{region_number}"

            text_bbox = draw.textbbox(
                (0, 0),
                label,
                font=font
            )

            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]

            label_y = max(0, y1 - text_height - 6)

            draw.rectangle(
                [
                    x1,
                    label_y,
                    x1 + text_width + 6,
                    label_y + text_height + 4
                ],
                fill=box_color
            )

            draw.text(
                (x1 + 3, label_y + 2),
                label,
                fill=(255, 255, 255),
                font=font
            )

        print(
            f"{lesion_type}: {region_number} regions in combined map.",
            flush=True
        )

    output.save(output_path)

    print("Combined five-model segmentation map saved!", flush=True)


# ---------------- HOME ----------------


@app.route("/")
def home():
    session.clear()
    return redirect(url_for("login"))



@app.route("/screening", methods=["GET", "POST"])
@login_required
def index():

    # Get all registered patients
    conn = get_db_connection()

    patients = conn.execute(
        "SELECT id, patient_code, full_name FROM patients ORDER BY full_name"
    ).fetchall()

    conn.close()

    print("REGISTERED PATIENTS:", len(patients))

    if request.method == "POST":

        patient_id = request.form.get("patient_id", "").strip()

        if not patient_id:
            return render_template(
                "index.html",
                error="Please select a registered patient.",
                patients=patients
            )

        # Verify patient
        conn = get_db_connection()

        patient = conn.execute(
            "SELECT id FROM patients WHERE id = ?",
            (patient_id,)
        ).fetchone()

        conn.close()

        if not patient:
            return render_template(
                "index.html",
                error="Selected patient was not found.",
                patients=patients
            )

        # Validate uploaded image
        if "retinal_image" not in request.files:
            return render_template(
                "index.html",
                error="Please select an image.",
                patients=patients
            )

        file = request.files["retinal_image"]

        if file.filename == "":
            return render_template(
                "index.html",
                error="No image selected.",
                patients=patients
            )

        if not file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
            return render_template(
                "index.html",
                error="Please upload a JPG, JPEG or PNG image.",
                patients=patients
            )

        filename = secure_filename(file.filename)
        unique_name = str(uuid.uuid4()) + "_" + filename
        image_path = os.path.join(UPLOAD_DIR, unique_name)

        file.save(image_path)

        conn = None

        try:
            screening_start = time.perf_counter()

            print("\n========== SCREENING STARTED ==========", flush=True)
            # ==========================================
            # STEP 1: DIABETIC RETINOPATHY GRADING
            # ==========================================

            print("STEP 1: Starting DR grading...", flush=True)
            step_start = time.perf_counter()

            grade_image = prepare_image(image_path, 224)

            grade_input = preprocess_input(
                np.expand_dims(grade_image.copy(), axis=0)
            )

            grade_predictions = grading_model(
                grade_input,
                training=False
            )
            # Handle Keras multi-output predictions safely
            if isinstance(grade_predictions, dict):
                dr_output = grade_predictions["dr_grade"]
                edema_output = grade_predictions["edema_risk"]
            elif isinstance(grade_predictions, (list, tuple)):
                output_names = grading_model.output_names

                dr_index = output_names.index("dr_grade")
                edema_index = output_names.index("edema_risk")

                dr_output = grade_predictions[dr_index]
                edema_output = grade_predictions[edema_index]

            else:
                 raise ValueError(
                    "Expected two outputs: dr_grade and edema_risk."
                )     


            dr_probs = np.asarray(dr_output)[0]
            edema_probs = np.asarray(edema_output)[0]

            dr_class = int(np.argmax(dr_probs))
            edema_class = int(np.argmax(edema_probs))

            dr_confidence = float(np.max(dr_probs)) * 100
            edema_confidence = float(np.max(edema_probs)) * 100

            print("STEP 1: DR grading completed!", flush=True)
            print(
              f"[TIME] DR grading: {time.perf_counter() - step_start:.2f} seconds",
               flush=True
            )

            # ==========================================
            # STEP 2: MA AND HE SEGMENTATION
            # ==========================================

            print("STEP 2: Starting MA and HE...", flush=True)

            seg_image = prepare_image(image_path, 512)
            step_start = time.perf_counter()

            seg_input = np.expand_dims(
                seg_image / 255.0,
                axis=0
            )

            ma_prediction = ma_model(
                seg_input,
                training=False
            ).numpy()

            he_prediction = he_model(
                seg_input,
                training=False
            ).numpy()
            print(
              f"[TIME] MA + HE predictions: {time.perf_counter() - step_start:.2f} seconds",
              flush=True
            )

            ma_overlay_name = "MA_" + unique_name
            he_overlay_name = "HE_" + unique_name
         

            create_overlay(
                seg_image,
                ma_prediction,
                0.5,
                os.path.join(UPLOAD_DIR, ma_overlay_name),
                lesion_type="MA"
            )

            create_overlay(
                seg_image,
                he_prediction,
                0.3,
                os.path.join(UPLOAD_DIR, he_overlay_name),
                lesion_type="HE"
            )

            print("STEP 2: MA and HE completed!", flush=True)

            # ==========================================
            # STEP 3: OD, SE AND EX SEGMENTATION
            # ==========================================

            print("STEP 3: Starting OD, SE and EX...", flush=True)
            step_start = time.perf_counter()

            # OD requires 512 x 768 input
            od_seg_input = prepare_segmentation_input(
            image_path,
            width=768,
            height=512
            )

            # SE and EX require 512 x 512 input
            se_ex_seg_input = prepare_segmentation_input(
            image_path,
            width=512,
            height=512
            )

            print("OD MODEL: Starting...", flush=True)
            od_prediction = od_model(
            od_seg_input,
            training=False
            ).numpy()
            print("OD MODEL: Completed!", flush=True)

            print("SE MODEL: Starting...", flush=True)
            se_prediction = se_model(
            se_ex_seg_input,
            training=False
            ).numpy()
            print("SE MODEL: Completed!", flush=True)

            print("EX MODEL: Starting...", flush=True)
            ex_prediction = ex_model(
            se_ex_seg_input,
            training=False
            ).numpy()
            print("EX MODEL: Completed!", flush=True)
            

            # Create overlay filenames
            od_overlay_name = "OD_" + unique_name
            se_overlay_name = "SE_" + unique_name
            ex_overlay_name = "EX_" + unique_name
            combined_overlay_name = "COMBINED_" + unique_name
            overlay_start = time.perf_counter()

            # OD overlay
            create_general_overlay(
                image_path,
                od_prediction,
                SEGMENTATION_THRESHOLDS["OD"],
                os.path.join(UPLOAD_DIR, od_overlay_name),
                "OD",
                SEGMENTATION_COLORS["OD"]
            )

            # SE overlay
            create_general_overlay(
                image_path,
                se_prediction,
                SEGMENTATION_THRESHOLDS["SE"],
                os.path.join(UPLOAD_DIR, se_overlay_name),
                "SE",
                SEGMENTATION_COLORS["SE"]
            )

            # EX overlay
            create_general_overlay(
                image_path,
                ex_prediction,
                SEGMENTATION_THRESHOLDS["EX"],
                os.path.join(UPLOAD_DIR, ex_overlay_name),
                "EX",
                SEGMENTATION_COLORS["EX"]
            )

            # Combined overlay
            # Combined five-model overlay
            create_combined_overlay(
            image_path,
            {
             "MA": ma_prediction,
             "HE": he_prediction,
             "OD": od_prediction,
             "SE": se_prediction,
             "EX": ex_prediction
            },
            os.path.join(UPLOAD_DIR, combined_overlay_name)
    )
            print(
    f"[TIME] All additional overlays: {time.perf_counter() - overlay_start:.2f} seconds",
    flush=True
)

            print("STEP 3: All segmentation models completed!", flush=True)

            # ==========================================
            # STEP 4: PREPARE SCREENING RESULT
            # ==========================================

            print("STEP 4: Saving screening results...", flush=True)

            result = {
                "image": unique_name,
                "original_image": unique_name,
                "patient_id": int(patient_id),

                "grade": GRADE_LABELS[dr_class],
                "grade_number": dr_class,
                "grade_confidence": round(dr_confidence, 2),
                "dr_score": round(dr_confidence, 2),

                "edema_class": edema_class,
                "edema_confidence": round(edema_confidence, 2),
                "edema_score": round(edema_confidence, 2),

                "ma_overlay": ma_overlay_name,
                "he_overlay": he_overlay_name,
                "od_overlay": od_overlay_name,
                "se_overlay": se_overlay_name,
                "ex_overlay": ex_overlay_name,
                "combined_overlay": combined_overlay_name
            }

            # ==========================================
            # STEP 5: SAVE TO DATABASE
            # ==========================================

            conn = get_db_connection()

            cursor = conn.execute(
                """
                INSERT INTO screenings (
                    patient_id,
                    user_id,
                    original_image,
                    dr_grade,
                    dr_grade_number,
                    dr_score,
                    edema_class,
                    edema_score,
                    ma_overlay,
                    he_overlay,
                    review_status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(patient_id),
                    session["user_id"],
                    unique_name,
                    GRADE_LABELS[dr_class],
                    dr_class,
                    round(dr_confidence, 2),
                    edema_class,
                    round(edema_confidence, 2),
                    ma_overlay_name,
                    he_overlay_name,
                    "Pending Review"
                )
            )

            result["screening_id"] = cursor.lastrowid

            # Get patient information
            patient_details = conn.execute(
                """
                SELECT patient_code, full_name, age, gender, contact
                FROM patients
                WHERE id = ?
                """,
                (int(patient_id),)
            ).fetchone()

            # Get screening information
            saved_screening = conn.execute(
                """
                SELECT created_at, review_status
                FROM screenings
                WHERE id = ?
                """,
                (result["screening_id"],)
            ).fetchone()

            if patient_details:
                result["patient_code"] = patient_details["patient_code"]
                result["patient_name"] = patient_details["full_name"]
                result["patient_age"] = patient_details["age"]
                result["patient_gender"] = patient_details["gender"]
                result["patient_contact"] = patient_details["contact"]

            if saved_screening:
                result["screening_date"] = saved_screening["created_at"]
                result["review_status"] = saved_screening["review_status"]

            conn.commit()
            conn.close()
            conn = None

            print("Screening result saved successfully!", flush=True)
            print(
    f"[TIME] TOTAL SCREENING: {time.perf_counter() - screening_start:.2f} seconds",
    flush=True
)
            print("========== SCREENING COMPLETED ==========\n", flush=True)

            # ==========================================
            # STEP 6: DISPLAY RESULT PAGE
            # ==========================================

            return render_template(
                "result.html",
                result=result
            )

        except Exception as error:

            print("PREDICTION ERROR:", error, flush=True)
            traceback.print_exc()

            if conn is not None:
                conn.rollback()
                conn.close()

            return render_template(
                "index.html",
                patients=patients,
                error="Unable to process this image. Please check the image and try again."
            )
            

    return render_template(
        "index.html",
        patients=patients
    )

# ---------------- VIEW PREVIOUS SCREENING REPORT ----------------

@app.route("/screening-report/<int:screening_id>")
@login_required
def screening_detail(screening_id):

    conn = get_db_connection()

    screening = conn.execute(
        """
        SELECT
            screenings.*,
            patients.patient_code,
            patients.full_name,
            patients.age,
            patients.gender,
            patients.contact
        FROM screenings
        JOIN patients
            ON screenings.patient_id = patients.id
        WHERE screenings.id = ?
        AND screenings.user_id = ?
        """,
        (screening_id, session["user_id"])
    ).fetchone()

    conn.close()

    if not screening:
        flash("Screening report not found.", "danger")
        return redirect(url_for("patients"))

    result = {
    "screening_id": screening["id"],
    "image": screening["original_image"],
    "original_image": screening["original_image"],
    "patient_id": screening["patient_id"],

    "grade": screening["dr_grade"],
    "grade_number": screening["dr_grade_number"],
    "grade_confidence": screening["dr_score"],
    "dr_score": screening["dr_score"],

    "edema_class": screening["edema_class"],
    "edema_confidence": screening["edema_score"],
    "edema_score": screening["edema_score"],

    "ma_overlay": screening["ma_overlay"],
    "he_overlay": screening["he_overlay"],
    "od_overlay": "OD_" + screening["original_image"],
    "se_overlay": "SE_" + screening["original_image"],
    "ex_overlay": "EX_" + screening["original_image"],
    "combined_overlay": "COMBINED_" + screening["original_image"],

    # Patient details
    "patient_code": screening["patient_code"],
    "patient_name": screening["full_name"],
    "patient_age": screening["age"],
    "patient_gender": screening["gender"],
    "patient_contact": screening["contact"],

    # Screening details
    "screening_date": screening["created_at"],
    "review_status": screening["review_status"]
}
    return render_template(
        "result.html",
        result=result
    )



# =========================================================
# DOWNLOAD SCREENING REPORT AS PDF
# VISIONSAKHI AI - RETINAL SCREENING RECORD
# =========================================================

@app.route("/download-report/<int:screening_id>")
@login_required
def download_report(screening_id):

    import os
    from io import BytesIO
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        Image as PDFImage,
        PageBreak
    )

    # -----------------------------------------------------
    # 1. FETCH PATIENT AND SCREENING DETAILS
    # -----------------------------------------------------

    conn = get_db_connection()

    try:
        screening = conn.execute(
            """
            SELECT
                screenings.*,
                patients.patient_code,
                patients.full_name,
                patients.age,
                patients.gender,
                patients.contact
            FROM screenings
            JOIN patients
                ON screenings.patient_id = patients.id
            WHERE screenings.id = ?
            AND screenings.user_id = ?
            """,
            (screening_id, session["user_id"])
        ).fetchone()

    finally:
        conn.close()

    if not screening:
        flash("Screening report not found.", "danger")
        return redirect(url_for("patients"))

    # Safely access database fields
    available_fields = set(screening.keys())

    def get_field(name, default=None):

        if name in available_fields:
            value = screening[name]

            if value is not None and str(value).strip():
                return value

        return default

    def safe(value):

        if value is None or str(value).strip() == "":
            return "Not recorded"

        return escape(str(value))

    # -----------------------------------------------------
    # 2. PDF DOCUMENT SETTINGS
    # -----------------------------------------------------

    pdf_buffer = BytesIO()

    PAGE_WIDTH, PAGE_HEIGHT = A4

    LEFT = 15 * mm
    RIGHT = 15 * mm
    TOP = 13 * mm
    BOTTOM = 17 * mm

    CONTENT_WIDTH = PAGE_WIDTH - LEFT - RIGHT

    NAVY = colors.HexColor("#263746")
    GREY = colors.HexColor("#D9DDE0")
    BORDER = colors.HexColor("#AAB3B9")
    TEXT = colors.HexColor("#252D32")
    MUTED = colors.HexColor("#657078")
    WHITE = colors.white

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        leftMargin=LEFT,
        rightMargin=RIGHT,
        topMargin=TOP,
        bottomMargin=BOTTOM,
        title="VisionSakhi AI Retinal Screening Report",
        author="VisionSakhi AI Academic Research Prototype"
    )

    # -----------------------------------------------------
    # 3. TEXT STYLES
    # -----------------------------------------------------

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        alignment=TA_CENTER,
        textColor=NAVY
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7,
        leading=9,
        alignment=TA_CENTER,
        textColor=MUTED
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=NAVY
    )

    body_style = ParagraphStyle(
        "BodyTextSmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10,
        textColor=TEXT
    )

    small_style = ParagraphStyle(
        "SmallText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=6.5,
        leading=8.5,
        textColor=MUTED
    )

    caption_style = ParagraphStyle(
        "ImageCaption",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7,
        leading=9,
        alignment=TA_CENTER,
        textColor=NAVY
    )

    def P(value, style=body_style):
        return Paragraph(str(value), style)

    story = []

    # -----------------------------------------------------
    # 4. TABLE AND HEADER HELPERS
    # -----------------------------------------------------

    def form_header():

        header = Table(
            [
                [
                    P(
                        "<b>VISIONSAKHI AI</b>",
                        ParagraphStyle(
                            "Brand",
                            parent=body_style,
                            fontName="Helvetica-Bold",
                            fontSize=9,
                            textColor=NAVY
                        )
                    ),
                    P(
                        "<b>RETINAL SCREENING REPORT</b>",
                        title_style
                    ),
                    P(
                        "ACADEMIC<br/>RESEARCH<br/>PROTOTYPE",
                        small_style
                    )
                ]
            ],
            colWidths=[
                CONTENT_WIDTH * 0.25,
                CONTENT_WIDTH * 0.50,
                CONTENT_WIDTH * 0.25
            ]
        )

        header.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.8, NAVY),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
        ]))

        return header

    def section_band(number, heading):

        table = Table(
            [[P(
                f"{number}. {escape(heading.upper())}",
                section_style
            )]],
            colWidths=[CONTENT_WIDTH]
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), GREY),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
        ]))

        return table

    def ruled_table(data, widths, header=False):

        table = Table(
            data,
            colWidths=widths,
            repeatRows=1 if header else 0
        )

        commands = [
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
        ]

        if header:
            commands.extend([
                ("BACKGROUND", (0, 0), (-1, 0), GREY),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")
            ])

        table.setStyle(TableStyle(commands))

        return table

    # -----------------------------------------------------
    # 5. IMAGE HELPERS
    # -----------------------------------------------------

    def find_image(filename):

        if not filename:
            return None

        filename = os.path.basename(str(filename))

        path = os.path.join(
            BASE_DIR,
            "static",
            "uploads",
            filename
        )

        return path if os.path.isfile(path) else None

    def image_panel(filename, caption, max_height=100):

        path = find_image(filename)

        panel_width = CONTENT_WIDTH / 2 - 7

        caption_para = P(
            escape(caption),
            caption_style
        )

        if not path:

            content = [
                [caption_para],
                [P("Image unavailable", small_style)]
            ]

        else:

            try:
                reader = ImageReader(path)
                width, height = reader.getSize()

                max_width = panel_width - 12

                scale = min(
                    max_width / width,
                    max_height / height
                )

                img = PDFImage(
                    path,
                    width=width * scale,
                    height=height * scale
                )

                content = [
                    [caption_para],
                    [img]
                ]

            except Exception as error:

                print("PDF image error:", str(error))

                content = [
                    [caption_para],
                    [P("Unable to display image", small_style)]
                ]

        panel = Table(
            content,
            colWidths=[panel_width]
        )

        panel.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
        ]))

        return panel

    # -----------------------------------------------------
    # 6. PAGE FOOTER
    # -----------------------------------------------------

    def footer(canvas, doc):

        canvas.saveState()

        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)

        canvas.line(
            LEFT,
            12 * mm,
            PAGE_WIDTH - RIGHT,
            12 * mm
        )

        canvas.setFont("Helvetica", 6.5)
        canvas.setFillColor(MUTED)

        canvas.drawString(
            LEFT,
            8 * mm,
            "VisionSakhi AI | Academic Research Prototype"
        )

        canvas.drawRightString(
            PAGE_WIDTH - RIGHT,
            8 * mm,
            f"Page {doc.page}"
        )

        canvas.restoreState()

    # =====================================================
    # PAGE 1 - PATIENT AND SCREENING RECORD
    # =====================================================

    story.append(form_header())
    story.append(Spacer(1, 8))

    story.append(P(
        "DIABETIC RETINOPATHY SCREENING",
        subtitle_style
    ))

    story.append(Spacer(1, 8))

    # PATIENT DETAILS

    story.append(section_band("1", "Patient Details"))
    story.append(Spacer(1, 5))

    patient_data = [
        [
            P("<b>Patient Name</b>"),
            P(safe(get_field("full_name"))),
            P("<b>Patient ID</b>"),
            P(safe(get_field("patient_code")))
        ],
        [
            P("<b>Age</b>"),
            P(safe(get_field("age"))),
            P("<b>Gender</b>"),
            P(safe(get_field("gender")))
        ],
        [
            P("<b>Contact Number</b>"),
            P(safe(get_field("contact"))),
            P("<b>Screening ID</b>"),
            P(safe(get_field("id")))
        ],
        [
            P("<b>Examination Date</b>"),
            P(safe(get_field("created_at"))),
            P("<b>Screening Status</b>"),
            P(safe(get_field("review_status", "Pending Review")))
        ]
    ]

    story.append(ruled_table(
        patient_data,
        [
            CONTENT_WIDTH * 0.19,
            CONTENT_WIDTH * 0.31,
            CONTENT_WIDTH * 0.17,
            CONTENT_WIDTH * 0.33
        ]
    ))

    story.append(Spacer(1, 10))

    # DR CLASSIFICATION

    story.append(section_band("2", "Diabetic Retinopathy Classification"))
    story.append(Spacer(1, 5))

    dr_data = [
        [
            P("<b>Parameter</b>"),
            P("<b>Recorded Model Output</b>")
        ],
        [
            P("Predicted DR Grade"),
            P(safe(get_field("dr_grade")))
        ],
        [
            P("DR Model Score"),
            P(
                safe(
                    str(get_field("dr_score")) + "%"
                    if get_field("dr_score") is not None
                    else None
                )
            )
        ]
    ]

    story.append(ruled_table(
        dr_data,
        [
            CONTENT_WIDTH * 0.42,
            CONTENT_WIDTH * 0.58
        ],
        header=True
    ))

    story.append(Spacer(1, 10))

    # EDEMA CLASSIFICATION

    story.append(section_band("3", "Edema Classification"))
    story.append(Spacer(1, 5))

    edema_data = [
        [
            P("<b>Parameter</b>"),
            P("<b>Recorded Model Output</b>")
        ],
        [
            P("Predicted Edema Class"),
            P(safe(get_field("edema_class")))
        ],
        [
            P("Edema Model Score"),
            P(
                safe(
                    str(get_field("edema_score")) + "%"
                    if get_field("edema_score") is not None
                    else None
                )
            )
        ]
    ]

    story.append(ruled_table(
        edema_data,
        [
            CONTENT_WIDTH * 0.42,
            CONTENT_WIDTH * 0.58
        ],
        header=True
    ))

    story.append(Spacer(1, 10))

    # SEGMENTATION RECORD

    story.append(section_band("4", "Retinal Segmentation Analysis"))
    story.append(Spacer(1, 5))

    segmentation_data = [
        [
            P("<b>Segmentation Model</b>"),
            P("<b>Feature Analysed</b>"),
            P("<b>Image Record</b>")
        ],
        [
            P("MA"),
            P("Microaneurysms"),
            P("See image documentation")
        ],
        [
            P("HE"),
            P("Haemorrhages"),
            P("See image documentation")
        ],
        [
            P("OD"),
            P("Optic Disc"),
            P("See image documentation")
        ],
        [
            P("SE"),
            P("Soft Exudates"),
            P("See image documentation")
        ],
        [
            P("EX"),
            P("Hard Exudates"),
            P("See image documentation")
        ]
    ]

    story.append(ruled_table(
        segmentation_data,
        [
            CONTENT_WIDTH * 0.22,
            CONTENT_WIDTH * 0.40,
            CONTENT_WIDTH * 0.38
        ],
        header=True
    ))

    story.append(Spacer(1, 10))

    # SCREENING SUMMARY

    story.append(section_band("5", "Screening Summary"))
    story.append(Spacer(1, 5))

    summary_data = [
        [
            P("<b>Screening Record</b>"),
            P(
                "AI-assisted retinal image classification and "
                "five-model segmentation outputs are recorded "
                "in this report."
            )
        ],
        [
            P("<b>Review Status</b>"),
            P(safe(get_field("review_status", "Pending Review")))
        ]
    ]

    story.append(ruled_table(
        summary_data,
        [
            CONTENT_WIDTH * 0.28,
            CONTENT_WIDTH * 0.72
        ]
    ))

    story.append(Spacer(1, 9))

    disclaimer = (
        "<b>IMPORTANT NOTICE:</b> VisionSakhi AI is an academic "
        "research prototype. It has not been clinically validated. "
        "The classification and segmentation results are experimental "
        "AI outputs and are not a medical diagnosis or a substitute "
        "for professional ophthalmological assessment."
    )

    disclaimer_table = Table(
        [[P(disclaimer, small_style)]],
        colWidths=[CONTENT_WIDTH]
    )

    disclaimer_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), GREY),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(disclaimer_table)

    # =====================================================
    # PAGE 2 - RETINAL IMAGE DOCUMENTATION
    # =====================================================

    story.append(PageBreak())

    story.append(form_header())
    story.append(Spacer(1, 8))

    story.append(P(
        "RETINAL IMAGE DOCUMENTATION",
        title_style
    ))

    story.append(Spacer(1, 4))

    story.append(P(
        "Patient: " + safe(get_field("full_name")) +
        " &nbsp;&nbsp;&nbsp; Patient ID: " +
        safe(get_field("patient_code")),
        subtitle_style
    ))

    story.append(Spacer(1, 10))

    original = get_field("original_image")

    combined = (
        "COMBINED_" + str(original)
        if original else None
    )

    # ORIGINAL AND COMBINED IMAGE

    story.append(section_band("6", "Fundus Image Record"))
    story.append(Spacer(1, 6))

    original_images = [
        [
            image_panel(
                original,
                "Original Uploaded Retinal Image",
                130
            ),
            image_panel(
                combined,
                "Combined Segmentation Overlay",
                130
            )
        ]
    ]

    story.append(Table(
        original_images,
        colWidths=[
            CONTENT_WIDTH / 2,
            CONTENT_WIDTH / 2
        ],
        style=TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3)
        ])
    ))

    story.append(Spacer(1, 10))

    # FIVE INDIVIDUAL SEGMENTATION IMAGES

    story.append(section_band("7", "Individual Segmentation Images"))
    story.append(Spacer(1, 6))

    segmentation_items = [
        (
            "Microaneurysms (MA)",
            get_field("ma_overlay")
        ),
        (
            "Haemorrhages (HE)",
            get_field("he_overlay")
        ),
        (
            "Optic Disc (OD)",
            "OD_" + str(original) if original else None
        ),
        (
            "Soft Exudates (SE)",
            "SE_" + str(original) if original else None
        ),
        (
            "Hard Exudates (EX)",
            "EX_" + str(original) if original else None
        )
    ]

    panels = [
        image_panel(filename, caption, 80)
        for caption, filename in segmentation_items
    ]

    image_rows = []

    for index in range(0, len(panels), 2):

        row = panels[index:index + 2]

        if len(row) == 1:
            row.append(P(""))

        image_rows.append(row)

    story.append(Table(
        image_rows,
        colWidths=[
            CONTENT_WIDTH / 2,
            CONTENT_WIDTH / 2
        ],
        style=TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
        ])
    ))

    story.append(Spacer(1, 8))

    story.append(P(
        "The images on this page are visual outputs generated by "
        "the VisionSakhi AI research prototype. They are provided "
        "for research documentation and review.",
        small_style
    ))

    # -----------------------------------------------------
    # 7. BUILD AND DOWNLOAD
    # -----------------------------------------------------

    document.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer
    )

    pdf_buffer.seek(0)

    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=(
            f"VisionSakhi_Retinal_Screening_Report_{screening_id}.pdf"
        )
    )



# ---------------- REGISTER ----------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get(
            "confirm_password", ""
        )

        if not full_name or not email or not password:
            flash("Please fill in all required fields.", "danger")

        elif password != confirm_password:
            flash("Passwords do not match.", "danger")

        elif len(password) < 8:
            flash("Password must contain at least 8 characters.", "danger")

        else:
            success = create_user(
                full_name,
                email,
                password
            )

            if success:
                flash(
                    "Registration successful! Please log in.",
                    "success"
                )
                return redirect(url_for("login"))

            flash(
                "This email is already registered.",
                "danger"
            )

    return render_template("register.html")


# ---------------- LOGIN ----------------

@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "POST":

        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        user = verify_user(email, password)

        if user:
            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]
            session["user_email"] = user["email"]

            flash("Welcome to VisionSakhi AI!", "success")

            return redirect(url_for("dashboard"))

        flash(
            "Invalid email or password.",
            "danger"
        )

    return render_template("login.html")





# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
@login_required
def dashboard():

    conn = get_db_connection()

    try:
        # Total registered patients
        total_patients = conn.execute(
            "SELECT COUNT(*) FROM patients"
        ).fetchone()[0]

        # Total screenings for the logged-in user
        total_screenings = conn.execute(
            """
            SELECT COUNT(*)
            FROM screenings
            WHERE user_id = ?
            """,
            (session["user_id"],)
        ).fetchone()[0]

        # Recent five screenings
        recent_screenings = conn.execute(
            """
            SELECT screenings.*, patients.full_name
            FROM screenings
            JOIN patients
                ON screenings.patient_id = patients.id
            WHERE screenings.user_id = ?
            ORDER BY screenings.created_at DESC
            LIMIT 5
            """,
            (session["user_id"],)
        ).fetchall()

        # DR grade distribution
        grade_data = conn.execute(
            """
            SELECT dr_grade, COUNT(*) AS count
            FROM screenings
            WHERE user_id = ?
            GROUP BY dr_grade
            """,
            (session["user_id"],)
        ).fetchall()

        grade_labels = [
            "No DR",
            "Mild NPDR",
            "Moderate NPDR",
            "Severe NPDR",
            "Proliferative DR"
        ]

        grade_counts = [0, 0, 0, 0, 0]

        grade_mapping = {
            "No Diabetic Retinopathy": 0,
            "Mild Non-Proliferative DR": 1,
            "Moderate Non-Proliferative DR": 2,
            "Severe Non-Proliferative DR": 3,
            "Proliferative DR": 4
        }

        for row in grade_data:
            grade_number = grade_mapping.get(row["dr_grade"])

            if grade_number is not None:
                grade_counts[grade_number] = row["count"]

        # Monthly screening activity
        monthly_data = conn.execute(
            """
            SELECT
                strftime('%Y-%m', created_at) AS month,
                COUNT(*) AS count
            FROM screenings
            WHERE user_id = ?
            GROUP BY month
            ORDER BY month
            """,
            (session["user_id"],)
        ).fetchall()

        month_labels = [
            row["month"] for row in monthly_data
        ]

        month_counts = [
            row["count"] for row in monthly_data
        ]

    finally:
        conn.close()

    return render_template(
        "dashboard.html",
        total_patients=total_patients,
        total_screenings=total_screenings,
        recent_screenings=recent_screenings,
        grade_labels=grade_labels,
        grade_counts=grade_counts,
        month_labels=month_labels,
        month_counts=month_counts,

        # Temporary compatibility with existing dashboard.html
        status_labels=[],
        status_counts=[]
    )

# ---------------- PATIENT MANAGEMENT ----------------

@app.route("/patients", methods=["GET", "POST"])
@login_required
def patients():

    if request.method == "POST":

        full_name = request.form.get("full_name", "").strip()
        age = request.form.get("age", "").strip()
        gender = request.form.get("gender", "").strip()
        contact = request.form.get("contact", "").strip()
        notes = request.form.get("notes", "").strip()

        if not full_name:
            flash("Patient name is required.", "danger")

        elif age and (not age.isdigit() or not 1 <= int(age) <= 120):
            flash("Please enter a valid age.", "danger")

        else:
            patient_code = "VS-" + uuid.uuid4().hex[:8].upper()

            conn = get_db_connection()

            cursor = conn.execute(
                """
                INSERT INTO patients
                (patient_code, full_name, age, gender, contact, notes)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_code,
                    full_name,
                    int(age) if age else None,
                    gender,
                    contact,
                    notes
                )
            )

            conn.commit()

        print("SCREENING RECORDS IN DATABASE:",
      conn.execute("SELECT COUNT(*) FROM screenings").fetchone()[0])

        conn.close()

        print("Screening result saved successfully!")
        

           

        flash(
                f"Patient registered successfully! Patient ID: {patient_code}",
                "success"
            )

        return redirect(url_for("patients"))

    conn = get_db_connection()

    patient_list = conn.execute(
        "SELECT * FROM patients ORDER BY created_at DESC"
    ).fetchall()

    conn.close()

    return render_template(
        "patients.html",
        patients=patient_list
    )
    # ---------------- PATIENT SCREENING HISTORY ----------------

@app.route("/patient-history/<int:patient_id>")
@login_required
def patient_history(patient_id):

    conn = get_db_connection()

    try:
        patient = conn.execute(
            """
            SELECT *
            FROM patients
            WHERE id = ?
            """,
            (patient_id,)
        ).fetchone()

        if patient is None:
            flash("Patient record not found.", "danger")
            return redirect(url_for("patients"))

        screenings = conn.execute(
            """
            SELECT *
            FROM screenings
            WHERE patient_id = ?
            AND user_id = ?
            ORDER BY created_at DESC
            """,
            (patient_id, session["user_id"])
        ).fetchall()

    finally:
        conn.close()

    return render_template(
        "patient_history.html",
        patient=patient,
        screenings=screenings
    )



# ---------------- LOGOUT ----------------

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.", "success")

    return redirect(url_for("login"))


# ---------------- FILE SIZE ERROR ----------------

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        error="Image is too large. Please upload an image under 10 MB."
    ), 413

# ==========================================
# GENERAL DASHBOARD CHATBOT API
# ==========================================

@app.route("/chatbot", methods=["POST"])
@login_required
def chatbot_api():

    try:
        data = request.get_json(silent=True) or {}

        user_message = data.get("message", "")
        chat_history = data.get("history", [])

        if not isinstance(user_message, str) or not user_message.strip():
            return jsonify({
                "error": "Please enter a message."
            }), 400

        if len(user_message) > 2000:
            return jsonify({
                "error": "Message is too long. Please use fewer than 2000 characters."
            }), 400

        answer = get_chatbot_response(
            user_message,
            chat_history
        )

        return jsonify({
            "response": answer
        })

    except Exception as e:

        print("VisionSakhi Chatbot API Error:", str(e))

        return jsonify({
            "error": "Unable to process your message right now."
        }), 500


# ==========================================
# REPORT ANALYSIS CHATBOT API
# ==========================================

@app.route("/analysis-chatbot", methods=["POST"])
@login_required
def analysis_chatbot_api():

    try:
        data = request.get_json(silent=True) or {}

        user_message = data.get("message", "")
        screening_id = data.get("screening_id")
        chat_history = data.get("history", [])

        if not isinstance(user_message, str) or not user_message.strip():
            return jsonify({
                "error": "Please enter a message."
            }), 400

        if len(user_message) > 2000:
            return jsonify({
                "error": "Message is too long."
            }), 400

        try:
            screening_id = int(screening_id)
        except (TypeError, ValueError):
            return jsonify({
                "error": "Invalid screening ID."
            }), 400

        conn = get_db_connection()

        try:
            cursor = conn.execute("""
                SELECT
                    id,
                    created_at,
                    dr_grade,
                    dr_grade_number,
                    dr_score,
                    edema_class,
                    edema_score,
                    ma_overlay,
                    he_overlay
                FROM screenings
                WHERE id = ? AND user_id = ?
            """, (screening_id, session["user_id"]))

            row = cursor.fetchone()

            if row is None:
                return jsonify({
                    "error": "Report not found or access denied."
                }), 404

            record = dict(row)

        finally:
            conn.close()

        # Prepare current report information for the AI assistant.
        screening_context = {
            "screening_id": record["id"],
            "screening_date": record["created_at"],

            "diabetic_retinopathy": {
                "predicted_grade": record["dr_grade"],
                "grade_number": record["dr_grade_number"],
                "model_score": record["dr_score"]
            },

            "edema_classification": {
                "predicted_class": record["edema_class"],
                "model_score": record["edema_score"]
            },

            "segmentation": {
                "microaneurysm_overlay_available": bool(
                    record["ma_overlay"]
                ),
                "hemorrhage_overlay_available": bool(
                    record["he_overlay"]
                )
            }
        }

        answer = get_analysis_chatbot_response(
            user_message=user_message,
            chat_history=chat_history,
            screening_context=screening_context
        )

        return jsonify({
            "response": answer
        })

    except Exception as e:

        print("Analysis Chatbot API Error:", str(e))

        return jsonify({
            "error": "Unable to process your report question."
        }), 500


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
