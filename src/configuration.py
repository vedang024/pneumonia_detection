import yaml,os
from src.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    ModelEvaluationConfig,
    ModelTrainerConfig,
)

class ConfigurationManager:

    def __init__(self, config_filepath: str = "config/config.yaml"):
        with open(config_filepath, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        if not isinstance(self.config, dict) or not self.config:
            raise ValueError(f"Configuration file is empty or invalid: {config_filepath}")

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config["data_ingestion"]

        return DataIngestionConfig(
            raw_data_path=config["raw_data_path"],
            train_data_path=config["train_data_path"],
            val_data_path=config["val_data_path"],
            test_data_path=config["test_data_path"],
            validation_size=config["validation_size"],
            random_state=config["random_state"],
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        config = self.config["data_transformation"]
        image_size = tuple(config["image_size"])
        if len(image_size) != 2 or any(dim <= 0 for dim in image_size):
            raise ValueError(f"Invalid data_transformation.image_size: {image_size}")
        if config["batch_size"] <= 0:
            raise ValueError(f"Invalid data_transformation.batch_size: {config['batch_size']}")

        return DataTransformationConfig(
            image_size=image_size,
            batch_size=config["batch_size"],
            color_mode=config["color_mode"],
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        config = self.config["model_trainer"]
        architecture = config["architecture"]
        image_size = tuple(config["image_size"])
        if len(image_size) != 2 or any(dim <= 0 for dim in image_size):
            raise ValueError(f"Invalid model_trainer.image_size: {image_size}")
        if config["channels"] <= 0:
            raise ValueError(f"Invalid model_trainer.channels: {config['channels']}")
        if architecture not in ["custom_cnn","resnet50","densenet121","efficientnetb0"]:
            raise ValueError(f"Unsupported architecture: {architecture}")

        return ModelTrainerConfig(
            architecture=architecture,
            image_size=image_size,
            channels=config["channels"],
            conv_block=config["conv_block"],
            dense_units=config["dense_units"],
            dense_dropout_rate=config["dense_dropout_rate"],
            learning_rate=config["learning_rate"],
            epochs=config["epochs"],
            patience=config["patience"],
            model_path=config[architecture]["model_path"],
            resnet50=config["resnet50"],
            densenet121=config["densenet121"],
            efficientnetb0=config["efficientnetb0"],
            custom_cnn=config["custom_cnn"]
        )

    def get_model_evaluation_config(self,architecture) -> ModelEvaluationConfig:
        config = self.config["model_evaluation"]
        evaluation_dir = os.path.join(
        config["evaluation_dir"],
        architecture
        )

        return ModelEvaluationConfig(
            evaluation_dir=evaluation_dir,
            threshold=config["threshold"],
            class_names=config["class_names"],
        )

    def get_prediction_config(self, architecture):

        from src.entity.config_entity import PredictionConfig

        config = self.config["prediction"]

        architecture = architecture.lower()

        if architecture not in config["architectures"]:
            raise ValueError(
                f"Unsupported prediction architecture: {architecture}"
            )

        architecture_config = config["architectures"][architecture]

        return PredictionConfig(
            model_path=architecture_config["model_path"],
            image_size=architecture_config["image_size"],
            color_mode=config["color_mode"],
            threshold=config["threshold"]
        )
