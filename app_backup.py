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

print("Loading VisionSakhi AI models...")

ma_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "MA_UNet_best.keras"),
    compile=False
)

he_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "HE_UNet_best.keras"),
    compile=False
)

# Additional segmentation models: OD, SE and EX
od_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "optic_disc_unet_final.keras"),
    compile=False
)

se_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "soft_exudates_unet_v1_best.keras"),
    compile=False
)

ex_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "hard_exudates_final_v6.keras"),
    compile=False
)

grading_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "Disease_Grading_finetuned_best.keras"),
    compile=False
)

print("All disease grading and five segmentation models loaded successfully!")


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
    "OD": 0.5,
    "SE": 0.5,
    "EX": 0.5
}

SEGMENTATION_COLORS = {
    "OD": (0, 180, 255),       # Blue
    "SE": (0, 255, 120),      # Green
    "EX": (255, 180, 0)        # Orange
}


def prepare_segmentation_input(image_path, width, height):
    """Resize an uploaded fundus image to a model's required dimensions."""
    image = Image.open(image_path).convert("RGB")
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    image_array = np.asarray(image).astype("float32")
    return np.expand_dims(image_array / 255.0, axis=0)


def create_general_overlay(image_path, prediction, threshold, output_path,
                           lesion_type, lesion_color):
    """Create an overlay at the original uploaded image dimensions."""
    original = Image.open(image_path).convert("RGB")
    base = np.asarray(original).astype("float32")

    probability_map = np.asarray(prediction[0, :, :, 0], dtype="float32")
    probability_image = Image.fromarray(probability_map, mode="F")
    probability_image = probability_image.resize(
        original.size,
        Image.Resampling.BILINEAR
    )
    probability_map = np.asarray(probability_image, dtype="float32")
    mask = probability_map >= threshold

    overlay = base.copy()
    color = np.asarray(lesion_color, dtype="float32")
    overlay[mask] = 0.55 * base[mask] + 0.45 * color

    output = Image.fromarray(np.clip(overlay, 0, 255).astype("uint8"))
    output.save(output_path)

    pixel_count = int(np.count_nonzero(mask))
    print(f"{lesion_type}: {pixel_count} predicted mask pixels.")
    return pixel_count


def create_combined_overlay(image_path, predictions, output_path):
    """Combine OD, SE and EX predictions on the original image."""
    original = Image.open(image_path).convert("RGB")
    base = np.asarray(original).astype("float32")
    combined = base.copy()

    for lesion_type, prediction in predictions.items():
        probability_map = np.asarray(
            prediction[0, :, :, 0], dtype="float32"
        )
        probability_image = Image.fromarray(probability_map, mode="F")
        probability_image = probability_image.resize(
            original.size,
            Image.Resampling.BILINEAR
        )
        probability_map = np.asarray(probability_image, dtype="float32")
        mask = probability_map >= SEGMENTATION_THRESHOLDS[lesion_type]
        color = np.asarray(SEGMENTATION_COLORS[lesion_type], dtype="float32")
        combined[mask] = 0.55 * combined[mask] + 0.45 * color

    Image.fromarray(
        np.clip(combined, 0, 255).astype("uint8")
    ).save(output_path)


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

            # ==========================================
            # STEP 1: DIABETIC RETINOPATHY GRADING
            # ==========================================

            print("STEP 1: Starting DR grading...", flush=True)

            grade_image = prepare_image(image_path, 224)

            grade_input = preprocess_input(
                np.expand_dims(grade_image.copy(), axis=0)
            )

            grade_predictions = grading_model(
                grade_input,
                training=False
            )

            dr_probs = grade_predictions["dr_grade"].numpy()[0]
            edema_probs = grade_predictions["edema_risk"].numpy()[0]

            dr_class = int(np.argmax(dr_probs))
            edema_class = int(np.argmax(edema_probs))

            dr_confidence = float(np.max(dr_probs)) * 100
            edema_confidence = float(np.max(edema_probs)) * 100

            print("STEP 1: DR grading completed!", flush=True)

            # ==========================================
            # STEP 2: MA AND HE SEGMENTATION
            # ==========================================

            print("STEP 2: Starting MA and HE...", flush=True)

            seg_image = prepare_image(image_path, 512)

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

            wide_seg_input = prepare_segmentation_input(
                image_path,
                width=768,
                height=512
            )

            print("OD MODEL: Starting...", flush=True)

            od_prediction = od_model(
                wide_seg_input,
                training=False
            ).numpy()

            print("OD MODEL: Completed!", flush=True)

            print("SE MODEL: Starting...", flush=True)

            se_prediction = se_model(
                wide_seg_input,
                training=False
            ).numpy()

            print("SE MODEL: Completed!", flush=True)

            print("EX MODEL: Starting...", flush=True)

            ex_prediction = ex_model(
                wide_seg_input,
                training=False
            ).numpy()

            print("EX MODEL: Completed!", flush=True)
            

            # Create overlay filenames
            od_overlay_name = "OD_" + unique_name
            se_overlay_name = "SE_" + unique_name
            ex_overlay_name = "EX_" + unique_name
            combined_overlay_name = "COMBINED_" + unique_name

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
            create_combined_overlay(
                image_path,
                {
                    "OD": od_prediction,
                    "SE": se_prediction,
                    "EX": ex_prediction
                },
                os.path.join(UPLOAD_DIR, combined_overlay_name)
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
# =========================================================


@app.route("/download-report/<int:screening_id>")
@login_required
def download_report(screening_id):

    from xml.sax.saxutils import escape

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

    # Create PDF in memory
    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "VisionTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#123B56"),
        alignment=TA_CENTER,
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "VisionSubtitle",
        parent=styles["Normal"],
        fontSize=13,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#456477"),
        spaceAfter=22
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#123B56"),
        spaceBefore=15,
        spaceAfter=10
    )

    normal_style = styles["BodyText"]

    story = []

    # -------------------------------------------------
    # TITLE
    # -------------------------------------------------

    story.append(Paragraph("<b>VisionSakhi AI</b>", title_style))

    story.append(Paragraph(
        "Diabetic Retinopathy Screening Report",
        subtitle_style
    ))

    # -------------------------------------------------
    # 1. PATIENT INFORMATION
    # -------------------------------------------------

    story.append(Paragraph(
        "<b>1. Patient Information</b>",
        heading_style
    ))

    patient_data = [
        ["Patient Name", str(screening["full_name"] or "N/A")],
        ["Patient ID", str(screening["patient_code"] or "N/A")],
        ["Age", str(screening["age"] or "N/A")],
        ["Gender", str(screening["gender"] or "N/A")],
        ["Contact", str(screening["contact"] or "N/A")]
    ]

    patient_table = Table(
        patient_data,
        colWidths=[150, 350]
    )

    patient_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1),
         colors.HexColor("#EAF2F7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold")
    ]))

    story.append(patient_table)

    # -------------------------------------------------
    # 2. SCREENING INFORMATION
    # -------------------------------------------------

    story.append(Paragraph(
        "<b>2. Screening Information</b>",
        heading_style
    ))

    screening_data = [
        ["Screening ID", str(screening["id"])],
        ["Screening Date", str(screening["created_at"] or "N/A")],
        ["Review Status", str(screening["review_status"] or "Pending Review")]
    ]

    screening_table = Table(
        screening_data,
        colWidths=[150, 350]
    )

    screening_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1),
         colors.HexColor("#EAF2F7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold")
    ]))

    story.append(screening_table)

    # -------------------------------------------------
    # 3. AI SCREENING RESULTS
    # -------------------------------------------------

    story.append(Paragraph(
        "<b>3. AI Screening Results</b>",
        heading_style
    ))

    result_data = [
        ["Parameter", "Model Output"],
        [
            "DR Grade",
            str(screening["dr_grade"] or "N/A")
        ],
        [
            "DR Model Score",
            f'{screening["dr_score"] if screening["dr_score"] is not None else "N/A"}%'
        ],
        [
            "Edema Class",
            str(screening["edema_class"] or "N/A")
        ],
        [
            "Edema Model Score",
            f'{screening["edema_score"] if screening["edema_score"] is not None else "N/A"}%'
        ]
    ]

    result_table = Table(
        result_data,
        colWidths=[200, 300]
    )

    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#123B56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(result_table)

    # -------------------------------------------------
    # 4. RETINAL IMAGE AND AI VISUALIZATIONS
    # -------------------------------------------------

    story.append(Paragraph(
        "<b>4. Retinal Image and AI Visualizations</b>",
        heading_style
    ))

    image_items = [
        ("Original Retinal Image", screening["original_image"]),
        ("MA Candidate Region Overlay", screening["ma_overlay"]),
        ("HE Candidate Region Overlay", screening["he_overlay"]),
        ("OD Segmentation Overlay", "OD_" + screening["original_image"]),
        ("SE Segmentation Overlay", "SE_" + screening["original_image"]),
        ("EX Segmentation Overlay", "EX_" + screening["original_image"]),
        ("Combined OD / SE / EX Overlay", "COMBINED_" + screening["original_image"])
    ]

    image_cells = []
    image_captions = []

    available_width = 155
    max_image_height = 145

    for caption, filename in image_items:

        image_path = None

        if filename:
            safe_filename = os.path.basename(str(filename))

            possible_path = os.path.join(
                BASE_DIR,
                "static",
                "uploads",
                safe_filename
            )

            if os.path.isfile(possible_path):
                image_path = possible_path

        if image_path:

            try:
                from reportlab.lib.utils import ImageReader

                image_reader = ImageReader(image_path)
                img_width, img_height = image_reader.getSize()

                scale = min(
                    available_width / img_width,
                    max_image_height / img_height
                )

                pdf_image = PDFImage(
                    image_path,
                    width=img_width * scale,
                    height=img_height * scale
                )

                image_cells.append(pdf_image)

            except Exception as e:
                print("PDF Image Error:", str(e))
                image_cells.append(
                    Paragraph("Image unavailable", normal_style)
                )

        else:
            image_cells.append(
                Paragraph("Image unavailable", normal_style)
            )

        image_captions.append(
            Paragraph(f"<b>{escape(caption)}</b>", normal_style)
        )

    image_rows = []
    for start in range(0, len(image_items), 3):
        row_captions = image_captions[start:start + 3]
        row_images = image_cells[start:start + 3]
        while len(row_captions) < 3:
            row_captions.append(Paragraph("", normal_style))
            row_images.append(Paragraph("", normal_style))
        image_rows.extend([row_captions, row_images])

    image_table = Table(
        image_rows,
        colWidths=[165, 165, 165]
    )

    image_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(image_table)

    # -------------------------------------------------
    # 5. IMPORTANT DISCLAIMER
    # -------------------------------------------------

    story.append(Paragraph(
        "<b>5. Important Disclaimer</b>",
        heading_style
    ))

    disclaimer = (
        "This report is generated by VisionSakhi AI, an academic "
        "research prototype. The displayed AI outputs and candidate "
        "region visualizations are model-generated results and are "
        "not confirmed clinical findings. Model scores are not "
        "clinically calibrated probabilities. This report must not "
        "be used as a standalone medical diagnosis or as a "
        "replacement for examination by a qualified eye-care "
        "professional."
    )

    story.append(Paragraph(disclaimer, normal_style))

    # -------------------------------------------------
    # GENERATE AND DOWNLOAD PDF
    # -------------------------------------------------

    document.build(story)

    pdf_buffer.seek(0)

    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"VisionSakhi_Report_{screening_id}.pdf"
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

    total_patients = conn.execute(
        "SELECT COUNT(*) FROM patients"
    ).fetchone()[0]

    total_screenings = conn.execute(
        "SELECT COUNT(*) FROM screenings WHERE user_id = ?",
        (session["user_id"],)
    ).fetchone()[0]

    recent_screenings = conn.execute(
        """
        SELECT screenings.*, patients.full_name
        FROM screenings
        JOIN patients ON screenings.patient_id = patients.id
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
        SELECT strftime('%Y-%m', created_at) AS month,
               COUNT(*) AS count
        FROM screenings
        WHERE user_id = ?
        GROUP BY month
        ORDER BY month
        """,
        (session["user_id"],)
    ).fetchall()

    month_labels = [row["month"] for row in monthly_data]
    month_counts = [row["count"] for row in monthly_data]

    # Review status distribution
    status_data = conn.execute(
        """
        SELECT review_status, COUNT(*) AS count
        FROM screenings
        WHERE user_id = ?
        GROUP BY review_status
        """,
        (session["user_id"],)
    ).fetchall()

    status_labels = [
        row["review_status"] or "Pending"
        for row in status_data
    ]

    status_counts = [
        row["count"]
        for row in status_data
    ]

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
        status_labels=status_labels,
        status_counts=status_counts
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
    app.run(debug=True)
