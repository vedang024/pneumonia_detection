from src.pipelines.prediction_pipeline import PredictionPipeline
from src.logger import logging

class PredictionService:

    SUPPORTED_ARCHITECTURES = {
        "custom_cnn",
        "resnet50",
        "densenet121",
        "efficientnetb0"
    }

    def __init__(self):
        self._pipelines = {}  #cache

    def get_pipeline(self, architecture):
        architecture = architecture.lower().strip()
        if architecture not in self.SUPPORTED_ARCHITECTURES:
            raise ValueError(f"Unsupported architecture: {architecture}")

        if architecture in self._pipelines:
            return self._pipelines[architecture]

        logging.info(f"Initializing prediction pipeline for {architecture}")

        pipeline = PredictionPipeline(
            architecture=architecture
        )

        return pipeline

    def predict(self, image_path, architecture):
        architecture = architecture.lower().strip()
        pipeline = self.get_pipeline(architecture)
        result = pipeline.predict(image_path=image_path,generate_explanation=True)
        self._pipelines[architecture] = pipeline
        logging.info(f"Prediction completed using {architecture}")

        return result
