
import tensorflow as tf

model_files = [
    "visionsakhi_eyepacs_idrid.keras",
    "Disease_Grading_finetuned_best.keras"
]

for filename in model_files:

    print("\n" + "=" * 60)
    print("MODEL:", filename)

    model = tf.keras.models.load_model(
        "models/" + filename,
        compile=False
    )

    print("Input:", model.input_shape)
    print("Output:", model.output_shape)

    print("\nPreprocessing layers:")

    for layer in model.layers:

        if isinstance(
            layer,
            (
                tf.keras.layers.Rescaling,
                tf.keras.layers.Normalization
            )
        ):
            print(layer.name)
            print(layer.get_config())

        elif isinstance(layer, tf.keras.layers.Lambda):
            print("Lambda:", layer.name)

    print("\nOutput names:", model.output_names)
