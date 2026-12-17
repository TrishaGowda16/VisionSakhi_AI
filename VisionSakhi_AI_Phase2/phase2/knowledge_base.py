"""PART 2 - KNOWLEDGE BASE: facts and first-order logic rules.

Sources
S1  ICO Guidelines for Diabetic Eye Care, updated 2017 (tables for high-resource settings)
S2  American Diabetes Association, retinopathy screening guidance (first eye exam)
S3  International Clinical DR Severity Scale, and Porwal et al. 2018 (IDRiD dataset)
P   A choice made for this project. It is not taken from a guideline.

Educational prototype only. The rules do not replace an ophthalmologist.
"""
from engine import Rule

FACTS = [
    # DR grades (S3)
    ('grade_name', 0, 'no diabetic retinopathy'),
    ('grade_name', 1, 'mild non-proliferative diabetic retinopathy (mild NPDR)'),
    ('grade_name', 2, 'moderate non-proliferative diabetic retinopathy (moderate NPDR)'),
    ('grade_name', 3, 'severe non-proliferative diabetic retinopathy (severe NPDR)'),
    ('grade_name', 4, 'proliferative diabetic retinopathy (PDR)'),

    # Edema risk grades of the IDRiD dataset. They depend on where hard exudates are seen.
    ('edema_name', 0, 'no visible hard exudates, so no edema risk was found'),
    ('edema_name', 1, 'hard exudates are present, but more than one disc diameter from the centre of the macula'),
    ('edema_name', 2, 'hard exudates are within one disc diameter of the centre of the macula, which is the highest risk group'),

    # Retinal features (S3)
    ('lesion', 'microaneurysm'),
    ('lesion', 'haemorrhage'),
    ('lesion', 'hard_exudate'),
    ('lesion', 'soft_exudate'),
    ('normal_structure', 'optic_disc'),

    # Phase 1 segmentation models
    ('model_for', 'microaneurysm', 'MA_UNet_best.keras'),
    ('model_for', 'haemorrhage', 'HE_UNet_best.keras'),
    ('model_for', 'optic_disc', 'OD_UNet_best.keras'),
    ('model_for', 'soft_exudate', 'SE_UNet_v2_best.keras'),
    ('model_for', 'hard_exudate', 'EX_UNet_best.keras'),

    # Definitions
    ('definition', 'diabetic_retinopathy', 'Diabetic retinopathy (DR) is damage to the small blood vessels of the retina caused by diabetes. It may cause no symptoms at first, and it can lead to loss of sight.'),
    ('definition', 'edema', 'Diabetic macular edema is swelling of the macula, the central part of the retina, caused by fluid that leaks from damaged vessels. The Phase 1 model gives only an edema risk (0 to 2), not a confirmed diagnosis.'),
    ('definition', 'microaneurysm', 'A microaneurysm is a tiny bulge in a small retinal blood vessel. It looks like a small red dot and is often the first visible sign of DR.'),
    ('definition', 'haemorrhage', 'A retinal haemorrhage is bleeding from a damaged vessel in the retina. It looks like a dark red spot or blot.'),
    ('definition', 'hard_exudate', 'Hard exudates are yellow deposits of fat and protein that leaked from damaged vessels. Near the macula they suggest a risk of edema.'),
    ('definition', 'soft_exudate', 'Soft exudates, also called cotton wool spots, are pale, fluffy areas where the nerve fibre layer has too little blood supply.'),
    ('definition', 'optic_disc', 'The optic disc is the place where the optic nerve leaves the eye. It is a normal structure, not a lesion.'),
    ('definition', 'fundus_photo', 'A fundus photograph is a picture of the inner back surface of the eye, showing the retina, optic disc, macula and blood vessels.'),
    ('definition', 'visionsakhi', 'VisionSakhi AI is a student research prototype for diabetic retinopathy screening. Phase 1 analyses a retinal image and predicts the DR grade, edema risk and retinal features. Phase 2 is this chatbot, which explains screening using facts and rules.'),
    ('definition', 'overlay', 'An overlay shows predicted regions in colour on the retinal image: microaneurysms red, haemorrhages yellow, optic disc blue, soft exudates purple and hard exudates green. The combined map shows all five together.'),
]

# Questions asked when a patient detail is missing
QUESTIONS = {
    'diabetes_type': 'Is it type 1 or type 2 diabetes?',
    'years': 'How many years ago was diabetes diagnosed?',
    'grade': 'What is the DR grade (0 to 4)?',
    'edema': 'What is the edema risk grade (0 to 2)?',
    'image': 'Is the retinal image clear or blurred?',
}

RULES = [
    # --- what the grades tell us ---
    # R1: grade 1 or more means that the patient has some DR (S3)
    Rule(('has_dr', '?p'), [('grade', '?p', '?g'), ('ge', '?g', 1)]),
    # R2: edema grade 1 or more means an edema risk (S3)
    Rule(('edema_risk', '?p'), [('edema', '?p', '?e'), ('ge', '?e', 1)]),
    # R3: no DR and no edema risk means no finding
    Rule(('no_finding', '?p'), [('grade', '?p', 0), ('edema', '?p', 0)]),

    # --- first screening (S2) ---
    # R4: type 2 diabetes: first eye exam at the time of diagnosis
    Rule(('needs_screening', '?p'), [('diabetes_type', '?p', 2)]),
    # R5: type 1 diabetes: first eye exam within 5 years, so it is due at 5 years
    Rule(('needs_screening', '?p'), [('diabetes_type', '?p', 1), ('years', '?p', '?y'), ('ge', '?y', 5)]),

    # --- referral (S1) ---
    # R6: DR that is moderate or worse needs referral
    Rule(('needs_referral', '?p'), [('has_dr', '?p'), ('grade', '?p', '?g'), ('ge', '?g', 2)]),
    # R7: an edema risk needs referral, at any DR grade
    Rule(('needs_referral', '?p'), [('edema_risk', '?p')]),

    # --- sight-threatening group ---
    # R8: severe NPDR or PDR. PDR is always included; severe NPDR is added to be careful (P)
    Rule(('sight_threatening', '?p'), [('has_dr', '?p'), ('grade', '?p', '?g'), ('ge', '?g', 3)]),
    # R9: exudates close to the macula, the highest edema risk (P)
    Rule(('sight_threatening', '?p'), [('edema_risk', '?p'), ('edema', '?p', 2)]),

    # --- next examination (S1). Only one of R10 to R15 fits each pair of grades ---
    # R10: no DR and no edema risk
    Rule(('recheck', '?p', '1 to 2 years'), [('no_finding', '?p')]),
    # R11: mild NPDR, no edema risk
    Rule(('recheck', '?p', '6 to 12 months'), [('grade', '?p', 1), ('edema', '?p', 0)]),
    # R12: moderate NPDR, no edema risk
    Rule(('recheck', '?p', '3 to 6 months'), [('grade', '?p', 2), ('edema', '?p', 0)]),
    # R13: edema risk 1 with grade 0, 1 or 2 (P: uses the S1 time for edema away from the centre)
    Rule(('recheck', '?p', 'about 3 months'), [('edema', '?p', 1), ('grade', '?p', '?g'), ('le', '?g', 2)]),
    # R14: severe NPDR with edema risk 0 or 1
    Rule(('recheck', '?p', 'less than 3 months'), [('grade', '?p', 3), ('edema', '?p', '?e'), ('le', '?e', 1)]),
    # R15: edema risk 2 with grade 0 to 3 (P: uses the S1 time for edema at the centre)
    Rule(('recheck', '?p', 'about 1 month'), [('edema', '?p', 2), ('grade', '?p', '?g'), ('le', '?g', 3)]),
    # R16: proliferative DR
    Rule(('recheck', '?p', 'less than 1 month'), [('grade', '?p', 4)]),

    # --- image quality (P). The user says whether the image is clear ---
    # R17: a result from a clear image can be used
    Rule(('result_usable', '?p'), [('image', '?p', 'clear')]),
    # R18: a blurred image should be taken again
    Rule(('retake_image', '?p'), [('image', '?p', 'blurred')]),

    # --- retinal features ---
    # R19: a retinal lesion is a sign of DR (S3)
    Rule(('sign_of_dr', '?f'), [('lesion', '?f')]),
    # R20: the system can show a sign of DR if there is a model for it
    Rule(('can_show', '?f'), [('sign_of_dr', '?f'), ('model_for', '?f', '?m')]),
]
for number, rule in enumerate(RULES, 1):
    rule.name = 'R' + str(number)
