
import os
import tensorflow as tf

MODEL_DIR = "models"

models = [
    "MA_UNet_best.keras",
    "HE_UNet_best.keras",
    "EX_UNet_best.keras",
    "EX_UNet_final.keras",
    "EX_UNet_latest.keras",
    "SE_UNet_v2_best.keras",
    "OD_UNet_best.keras"
]

for filename in models:
    path = os.path.join(MODEL_DIR, filename)

    print("\n" + "=" * 60)
    print("MODEL:", filename)

    if not os.path.exists(path):
        print("FILE NOT FOUND")
        continue

    try:
        model = tf.keras.models.load_model(
            path,
            compile=False
        )

        print("Input shape:", model.input_shape)
        print("Output shape:", model.output_shape)
        print("Parameters:", model.count_params())
        print("Loaded successfully!")

        del model

    except Exception as e:
        print("ERROR:", str(e))
