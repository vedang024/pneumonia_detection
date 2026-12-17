import os
import numpy as np
import tensorflow as tf
from pathlib import Path

from src.logger import logging

from src.explanability.grad_cam import GradCAM
from src.explanability.visualization import GradCAMVisualizer

class PredictionEngine:
    PREPROCESS_FUNCTIONS = {
        "resnet50": tf.keras.applications.resnet50.preprocess_input,
        "densenet121": tf.keras.applications.densenet.preprocess_input,
    }

    def __init__(
        self,
        model_path,
        image_size,
        color_mode="grayscale",
        threshold=0.5,
        architecture=None
    ):
        self.model_path = model_path
        self.image_size = tuple(image_size)
        self.color_mode = color_mode
        self.threshold = threshold
        self.architecture = architecture.lower() if architecture else None
        self.model = None
        self.grad_cam = None

    def _get_custom_objects(self):
        arch = self.architecture
        if arch is None and self.model_path:
            normalized_path = str(self.model_path).lower()
            for candidate in self.PREPROCESS_FUNCTIONS:
                if candidate in normalized_path:
                    arch = candidate
                    break

        preprocess_fn = self.PREPROCESS_FUNCTIONS.get(arch)
        if preprocess_fn is not None:
            return {"preprocess_input": preprocess_fn}
        return None

    def generate_explanation(
        self,
        input_image,
        predicted_class,
        pneumonia_probability,
        image_path
    ):

        class_index = (
            1 if predicted_class == "PNEUMONIA" else 0
        )

        if self.grad_cam is None:
            self.grad_cam = GradCAM(self.model)

        heatmap = self.grad_cam.generate_heatmap(
            input_image[0],
            class_index=class_index
        )
        visualizer = GradCAMVisualizer()

        output_dir = "artifacts/explainability/predictions"
        os.makedirs(output_dir, exist_ok=True)

        image_name = Path(image_path).stem
        visualization_path = os.path.join(
            output_dir,
            f"{image_name}_gradcam.png"
        )

        visualizer.create_visualization(
            image=input_image[0],
            heatmap=heatmap,
            output_path=visualization_path,
            predicted_class=predicted_class,
            confidence=pneumonia_probability
        )

        logging.info(f"Grad-CAM visualization saved: {visualization_path}")

        return visualization_path


    def load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Trained model not found: {self.model_path}"
            )
        self.model = tf.keras.models.load_model(
            self.model_path,
            custom_objects=self._get_custom_objects(),
            compile=False
        )
        self.grad_cam = None
        logging.info(f"Model loaded from: {self.model_path}")
        return self.model

    def preprocess_image(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"Input image not found: {image_path}"
            )
        image = tf.keras.utils.load_img(
            image_path,
            color_mode=self.color_mode,
            target_size=self.image_size
        )

        image = tf.keras.utils.img_to_array(image)
        image = image.astype("float32") / 255.0
        image = np.expand_dims(image, axis=0)

        return image

    def predict(self, image_path, generate_explanation=True):

        if self.model is None:
            self.load_model()
        input_image = self.preprocess_image(image_path)

        prediction = self.model.predict(
            input_image,
            verbose=0
        )

        pneumonia_probability = float(
            np.asarray(prediction).reshape(-1)[0]
        )

        predicted_class = (
            "PNEUMONIA"
            if pneumonia_probability >= self.threshold
            else "NORMAL"
        )

        result = {
            "predicted_class": predicted_class,
            "pneumonia_probability": pneumonia_probability,
            "normal_probability": 1.0 - pneumonia_probability,
            "input_image": image_path
        }

        if generate_explanation:

            visualization_path = self.generate_explanation(
                input_image=input_image,
                predicted_class=predicted_class,
                pneumonia_probability=pneumonia_probability,
                image_path=image_path
            )

            result["visualization_path"] = visualization_path

        logging.info(
            f"Prediction: {predicted_class}, "
            f"Pneumonia probability: {pneumonia_probability:.4f}"
        )

        return result
