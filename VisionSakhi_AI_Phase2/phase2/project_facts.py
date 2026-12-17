"""Extra facts about the VisionSakhi project (from our own Phase 1 work)."""

PROJECT_FACTS = [
    ('definition', 'unet', 'U-Net is a neural network for image segmentation. An encoder extracts features, a decoder rebuilds the image size, and skip connections keep fine details. Phase 1 uses five U-Net models, one for each retinal feature.'),
    ('definition', 'mobilenet', 'MobileNetV2 is the backbone of the Phase 1 classifier. It takes a 224 x 224 retinal image and has two outputs: the DR grade (5 classes) and the edema risk (3 classes).'),
    ('definition', 'image_quality', 'Image quality means how clear the retinal photograph is. A blurred image can make the prediction less reliable, so it should be taken again.'),
    ('definition', 'limitations', 'VisionSakhi AI is a research prototype. It is not clinically validated, cannot confirm a diagnosis, can be wrong on blurred images, and does not segment blood vessels.'),
    ('definition', 'workflow', 'In Phase 1 the user selects a patient and uploads a retinal image. The classifier predicts the DR grade and edema risk, five U-Net models mark retinal features, and the result is saved and can be downloaded as a PDF report.'),
    ('definition', 'architecture', 'VisionSakhi has two parts. Phase 1 is a Flask app with a MobileNetV2 classifier, five U-Net models and a SQLite database. Phase 2 is this chatbot: intent recognition, a knowledge base of facts and rules, an inference engine and dialogue memory.'),
    ('definition', 'technology', 'Phase 1 uses Python, Flask, Keras models, SQLite and HTML templates. Phase 2 uses Python, Flask and scikit-learn (TF-IDF). The reasoning engine is plain Python and needs no AI API.'),
    ('definition', 'segmentation', 'Segmentation marks which pixels of an image belong to a feature. Here it marks five retinal features. A marked region is a prediction, not a confirmed lesion.'),
    ('definition', 'diabetes', 'Diabetes is a long-term disease in which the blood sugar is too high. Over time it can damage small blood vessels, including those of the retina.'),
    ('definition', 'retina', 'The retina is the light-sensitive layer at the back of the eye. It turns light into signals for the brain.'),
    ('definition', 'macula', 'The macula is the central part of the retina. It gives sharp, detailed vision.'),
    ('definition', 'prevention', 'Good control of blood sugar, blood pressure and blood fats lowers the risk of diabetic retinopathy, and regular eye exams help to find it early. A doctor must decide the right plan for each person.'),
    ('definition', 'accuracy', 'In our recorded experiments, the classifier reached 75.41% accuracy (macro F1 42.01%) on EyePACS validation images and 55.34% accuracy (macro F1 42.39%) in one IDRiD experiment. These are separate experiments. It is not accurate enough for medical use.'),
    # answers to "why" questions about the design
    ('reason', 'five_models', 'Each retinal feature has a different size, colour and shape, so one U-Net was trained for each: microaneurysms, haemorrhages, optic disc, soft exudates and hard exudates.'),
    ('reason', 'combined_map', 'The combined map shows the output of all five U-Net models on one image, so the user can see the predicted regions together. Separate overlays are also available.'),
    ('reason', 'unet', 'U-Net was used because it labels every pixel, and its skip connections keep small details. That matters for tiny features such as microaneurysms.'),
    ('reason', 'mobilenet', 'MobileNetV2 was used because it is a small, fast network that was already trained on many images, so it can be adapted with a limited retinal dataset (transfer learning).'),
]
