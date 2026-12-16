import tensorflow as tf
import numpy as np
import os

from src.explanability.grad_cam import GradCAM
from src.explanability.visualization import GradCAMVisualizer

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --------------------------------------------------
# 1. Load trained model
# --------------------------------------------------

model_path = "artifacts/models/resnet50/best_model.keras"
model = tf.keras.models.load_model(
    model_path,
    custom_objects={
        "preprocess_input": preprocess_input
    },
    compile=False
)

print("\nModel loaded successfully!")
print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)


# --------------------------------------------------
# 2. Select a test image
# --------------------------------------------------

image_path = "data\\raw\\test\\NORMAL\\IM-0001-0001.jpeg"

if not os.path.exists(image_path):
    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )


# --------------------------------------------------
# 3. Load and preprocess image
# --------------------------------------------------

image = tf.keras.utils.load_img(
    image_path,
    color_mode="grayscale",
    target_size=(244, 244)
)

image = tf.keras.utils.img_to_array(image)

image = image / 255.0

print("\nImage loaded successfully!")
print("Image shape:", image.shape)


# --------------------------------------------------
# 4. Generate prediction
# --------------------------------------------------

input_image = tf.expand_dims(image, axis=0)

prediction = model.predict(input_image, verbose=0)[0][0]

predicted_class = (
    "PNEUMONIA" if prediction >= 0.5 else "NORMAL"
)

print("\nPrediction:", predicted_class)
print("Pneumonia probability:", prediction)


# --------------------------------------------------
# 5. Generate Grad-CAM heatmap
# --------------------------------------------------

grad_cam = GradCAM(model)

heatmap = grad_cam.generate_heatmap(image)

# Generate visualization

visualizer = GradCAMVisualizer(
    alpha=0.4,
    colormap="jet"
)

output_path = (
    "artifacts/explainability/grad_cam/"
    "resnet_cnn_visualization.png"
)

visualizer.create_visualization(
    image=image,
    heatmap=heatmap,
    output_path=output_path,
    predicted_class=predicted_class,
    confidence=prediction
)

print("\nGrad-CAM generated successfully!")
print("Selected convolutional layer:", grad_cam.layer_name)
print("Heatmap shape:", heatmap.shape)
print("Heatmap minimum:", np.min(heatmap))
print("Heatmap maximum:", np.max(heatmap))
