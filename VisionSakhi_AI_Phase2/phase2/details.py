"""The "key points" under each answer. They are stored as facts:  detail(type, name, text)"""

POINTS = {
    # ---------- topics ----------
    ('definition', 'diabetic_retinopathy'): [
        'High blood sugar weakens the small vessels over the years, so they can leak or bleed.',
        'It has five grades, from 0 (no DR) to 4 (proliferative DR).',
        'Later it may cause blurred vision, floating spots or dark areas.',
        'Regular eye exams can find it early, before sight is lost.'],
    ('definition', 'edema'): [
        'It can blur the central vision that we use for reading and recognising faces.',
        'It can occur at any stage of diabetic retinopathy.',
        'Hard exudates near the macula suggest a higher risk.',
        'An ophthalmologist confirms it with an eye examination.'],
    ('definition', 'microaneurysm'): [
        'It is the main finding in mild NPDR (grade 1).',
        'It is very small, so it is difficult to see in a blurred image.',
        'VisionSakhi marks it in red with its own U-Net model.'],
    ('definition', 'haemorrhage'): [
        'It is a sign of diabetic retinopathy.',
        'Many haemorrhages can mean a more severe grade.',
        'VisionSakhi marks it in yellow with its own U-Net model.'],
    ('definition', 'hard_exudate'): [
        'They are a sign of diabetic retinopathy.',
        'The edema risk grade depends on how close they are to the centre of the macula.',
        'VisionSakhi marks them in green with its own U-Net model.'],
    ('definition', 'soft_exudate'): [
        'They are a sign of diabetic retinopathy.',
        'They have soft, unclear edges, while hard exudates have sharper edges.',
        'VisionSakhi marks them in purple with its own U-Net model.'],
    ('definition', 'optic_disc'): [
        'It looks like a bright, round area in the retinal image.',
        'It is bright like an exudate, so marking it helps to tell them apart.',
        'VisionSakhi marks it in blue with its own U-Net model.'],
    ('definition', 'fundus_photo'): [
        'It is taken through the pupil with a special camera.',
        'It can show signs of DR before the person notices any problem.',
        'VisionSakhi uses this photograph as its input.',
        'A clear photograph is important for a reliable prediction.'],
    ('definition', 'visionsakhi'): [
        'It shows a DR grade from 0 to 4 and an edema risk from 0 to 2.',
        'It marks five retinal features in different colours.',
        'It is not clinically validated and does not replace an ophthalmologist.'],
    ('definition', 'overlay'): [
        'A separate overlay is available for each feature.',
        'It helps the user to see where the models found something.',
        'These are predicted regions, not confirmed lesions.'],
    ('definition', 'unet'): [
        'It gives a label to every pixel, so it shows where a feature is.',
        'Its name comes from its U shape: down through the encoder and up through the decoder.',
        'The five models mark microaneurysms, haemorrhages, optic disc, soft exudates and hard exudates.'],
    ('definition', 'mobilenet'): [
        'It is a small and fast network, so it suits computers with less power.',
        'It was adapted to retinal images by transfer learning.',
        'After it come global average pooling, dropout and a dense layer with 256 units.'],
    ('definition', 'image_quality'): [
        'Small signs such as microaneurysms can be missed in a blurred image.',
        'VisionSakhi has no automatic quality check, so the user must look at the image and decide.',
        'My rules accept a result only when the user says that the image is clear.'],
    ('definition', 'limitations'): [
        'Its edema grade is only a risk prediction.',
        'The marked regions are predictions, not confirmed lesions.',
        'This chatbot knows only its stored facts and rules, and it understands only English.',
        'An ophthalmologist must confirm every result.'],
    ('definition', 'workflow'): [
        'Step 1: select the patient and upload the retinal image.',
        'Step 2: the classifier predicts the DR grade and the edema risk.',
        'Step 3: the U-Net models mark the five retinal features.',
        'Step 4: the result is saved, and this chatbot can explain it.'],
    ('definition', 'architecture'): [
        'intents.py finds out what the user is asking.',
        'dialogue.py remembers the conversation and asks for missing details.',
        'engine.py proves the answer by unification and chaining.',
        'knowledge_base.py stores the facts and the 20 rules.'],
    ('definition', 'technology'): [
        'Flask connects the web page to the Python code.',
        'TF-IDF and cosine similarity are used to understand the question.',
        'The chat page uses HTML, CSS and JavaScript.',
        'The chatbot works without the internet.'],
    ('definition', 'segmentation'): [
        'Classification gives one label for the whole image, while segmentation shows the exact place.',
        'The five features are microaneurysms, haemorrhages, hard exudates, soft exudates and the optic disc.',
        'Phase 1 uses one U-Net model for each feature.'],
    ('definition', 'diabetes'): [
        'In type 1, the body makes little or no insulin.',
        'In type 2, the body does not use insulin well. This type is more common.',
        'The damage to the retina is called diabetic retinopathy.',
        'People with diabetes need regular eye exams, even when they see well.'],
    ('definition', 'retina'): [
        'It has many small blood vessels that supply it with oxygen.',
        'High blood sugar can damage these vessels. This is called diabetic retinopathy.',
        'Its central part is called the macula.'],
    ('definition', 'macula'): [
        'We use it for reading, driving and recognising faces.',
        'Swelling in this area is called macular edema.',
        'Damage here affects the central vision, so findings near the macula are important.'],
    ('definition', 'prevention'): [
        'Take the medicines for diabetes exactly as the doctor advises.',
        'Go to regular eye exams, even without any symptoms.',
        'Do not smoke.',
        'See an eye doctor quickly if the vision changes suddenly.'],
    ('definition', 'accuracy'): [
        'Accuracy is the share of images that were graded correctly.',
        'Macro F1 gives every grade the same importance. It is lower here, so some grades are recognised poorly.',
        'This is why a doctor must confirm every result.'],

    # ---------- design questions ----------
    ('reason', 'five_models'): [
        'Each model can focus on one feature.',
        'Each model can be trained and checked on its own.',
        'One model can be improved without changing the others.',
        'The results can be shown separately or together in the combined map.'],
    ('reason', 'combined_map'): [
        'Microaneurysms are red, haemorrhages yellow and the optic disc blue.',
        'Soft exudates are purple and hard exudates green.',
        'It shows which features are close to each other.',
        'The regions are predictions, not confirmed lesions.'],
    ('reason', 'unet'): [
        'A classifier only says what is in the image. U-Net also shows where it is.',
        'It is a common choice for medical images.',
        'It can learn from a limited number of images with masks.'],
    ('reason', 'mobilenet'): [
        'It needs less memory than many larger networks.',
        'This is useful where only simple computers are available.',
        'The same backbone gives two outputs: the DR grade and the edema risk.'],

    # ---------- DR grades ----------
    ('grade_name', 0): [
        'No signs of DR are visible in the image.',
        'DR can still develop later, so regular eye exams must continue.',
        'With edema risk 0, my rules give the next exam in 1 to 2 years.'],
    ('grade_name', 1): [
        'Only microaneurysms are visible.',
        'This grade alone does not need referral in my rules.',
        'With edema risk 0, my rules give the next exam in 6 to 12 months.'],
    ('grade_name', 2): [
        'There are more changes than microaneurysms alone, but fewer than in severe NPDR.',
        'My rules recommend referral to an ophthalmologist.',
        'With edema risk 0, my rules give the next exam in 3 to 6 months.'],
    ('grade_name', 3): [
        'There are many haemorrhages or clear vessel changes, but no new abnormal vessels.',
        'My rules place it in the sight-threatening group and recommend referral.',
        'With edema risk 0, my rules give the next exam in less than 3 months.'],
    ('grade_name', 4): [
        'This is the most advanced stage. New abnormal vessels grow, and they can bleed.',
        'My rules place it in the sight-threatening group and recommend referral.',
        'My rules give the next exam in less than 1 month.'],

    # ---------- edema risk ----------
    ('edema_name', 0): [
        'A photograph cannot fully rule out edema.',
        'The DR grade must also be checked before deciding about referral.',
        'Regular eye exams must still continue.'],
    ('edema_name', 1): [
        'My rules recommend referral for this risk.',
        'If the DR grade is 0, 1 or 2, my rules give the next exam in about 3 months.',
        'It is a risk prediction, not a confirmed diagnosis.'],
    ('edema_name', 2): [
        'My rules recommend referral and place it in the sight-threatening group.',
        'If the DR grade is 0 to 3, my rules give the next exam in about 1 month.',
        'It is a risk prediction, not a confirmed diagnosis.'],
}
DETAILS = [('detail', kind, name, text) for (kind, name), texts in POINTS.items() for text in texts]

# When the chatbot asks for a missing detail:  (why it is needed, choices, buttons)
HELP = {
    'diabetes_type': ('The first eye exam is due at a different time for each type.',
                      ['Type 1: usually starts at a young age and needs insulin',
                       'Type 2: more common, usually starts in adults'], ['Type 1', 'Type 2']),
    'years': ('For type 1 diabetes, the date of the first eye exam depends on this.',
              ['Type only the number of years, for example 6'], []),
    'grade': ('My rules need this number. You can find it in the screening result.',
              ['0: no DR', '1: mild NPDR', '2: moderate NPDR', '3: severe NPDR', '4: proliferative DR'],
              ['0', '1', '2', '3', '4']),
    'edema': ('My rules need this number. You can find it in the screening result.',
              ['0: no visible hard exudates', '1: hard exudates away from the centre of the macula',
               '2: hard exudates close to the centre of the macula'], ['0', '1', '2']),
    'image': ('A blurred image can give a wrong prediction.',
              ['Clear: the blood vessels and the optic disc are easy to see',
               'Blurred: they look unclear or dark'], ['Clear', 'Blurred']),
}

# What the user can do after a patient answer:  intent -> (if YES, if NO)
STEPS = {
    'screening': (['Book a retinal examination.', 'Continue with regular exams after the first one.'],
                  ['Ask your doctor for the date of the first exam.', 'Go earlier if you notice any change in vision.']),
    'referral': (['Book a visit to an ophthalmologist.', 'Take the screening report and retinal image with you.',
                  'If vision gets worse suddenly, get medical help immediately.'],
                 ['Continue with regular eye exams.', 'Keep blood sugar and blood pressure under control.',
                  'Go to an eye doctor if you notice any change in vision.']),
    'sight': (['See an ophthalmologist soon. Early care can help to protect sight.',
               'This does not mean that sight will be lost.',
               'If vision gets worse suddenly, get medical help immediately.'],
              ['Continue with regular eye exams, because the grade can change.',
               'Go to an eye doctor if you notice any change in vision.']),
    'recheck': (['Note the date of the next exam.', 'Go earlier if you notice any change in vision.',
                 'The ophthalmologist may choose a different time.'], ['Ask your ophthalmologist for the date.']),
    'usable': (['Look at the DR grade and the edema risk together.', 'Show the result to an ophthalmologist.'],
               ['Clean the camera lens and take the image again.', 'Ask the patient to look straight and keep still.',
                'Do not use the present result for a decision.']),
}

# Questions offered as buttons after an answer
NEXT = {
    'screening': ['Why?', 'What is a fundus image?', 'What is diabetic retinopathy?'],
    'referral': ['Why?', 'When should I get checked again?', 'Is my sight at risk?'],
    'sight': ['Why?', 'Do I need to see an eye doctor?', 'When should I get checked again?'],
    'recheck': ['Why?', 'Do I need to see an eye doctor?', 'How can I prevent diabetic retinopathy?'],
    'usable': ['Why?', 'What is image quality?', 'What are the limitations of VisionSakhi?'],
    'grade_meaning': ['Do I need to see an eye doctor?', 'What are the stages of DR?', 'Why?'],
    'edema_meaning': ['What is macular edema?', 'Do I need to see an eye doctor?', 'Why?'],
    'stages': ['What does grade 3 mean?', 'Do I need to see an eye doctor?', 'How can I prevent diabetic retinopathy?'],
    'sign': ['Why?', 'Which signs of DR can the system show?', 'What is the combined map?'],
    'model': ['What is U-Net?', 'Why does the system need five segmentation models?', 'How accurate is the model?'],
    'can_show': ['What is the combined map?', 'What is a microaneurysm?', 'Why?'],
    'reason': ['How does VisionSakhi work?', 'How accurate is the model?', 'What are the limitations of VisionSakhi?'],
    'define': ['What are the stages of DR?', 'Do I need to see an eye doctor?', 'How does VisionSakhi work?'],
    'other': ['What is diabetic retinopathy?', 'Do I need to see an eye doctor?', 'How does VisionSakhi work?'],
}
