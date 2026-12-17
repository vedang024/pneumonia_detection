from src.configuration import ConfigurationManager
from src.components.prediction_engine import PredictionEngine
from src.logger import logging


class PredictionPipeline:
    def __init__(self, architecture=None):
        self.config_manager = ConfigurationManager()
        self.prediction_engine = None
        self.architecture = architecture

    def initialize_prediction_engine(self):
        if self.architecture is None:
            model_trainer_config = (
                self.config_manager.get_model_trainer_config()
            )
            architecture = model_trainer_config.architecture
        else:
            architecture = self.architecture

        prediction_config = (
            self.config_manager.get_prediction_config(
                architecture=architecture
            )
        )

        self.prediction_engine = PredictionEngine(
            model_path=prediction_config.model_path,
            image_size=prediction_config.image_size,
            color_mode=prediction_config.color_mode,
            threshold=prediction_config.threshold,
            architecture=architecture
        )

        self.prediction_engine.load_model()

        logging.info(f"Prediction engine initialized for {architecture}")

    def predict(self, image_path, generate_explanation=True):
        if self.prediction_engine is None:
            self.initialize_prediction_engine()
        result = self.prediction_engine.predict(
            image_path=image_path,
            generate_explanation=generate_explanation
        )
        result["architecture"] = self.architecture
        logging.info("Prediction Pipeline Completed")

        return result
