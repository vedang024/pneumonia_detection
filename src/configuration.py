import yaml
from dataclasses import dataclass


@dataclass
class DataIngestionConfig:
    raw_data_path: str
    train_data_path: str
    val_data_path: str
    test_data_path: str
    validation_size: float
    random_state: int

@dataclass
class DataTransformationConfig:
    image_size: tuple
    batch_size: int
    color_mode: str

@dataclass
class ModelTrainerConfig:
    image_size: tuple
    channels: int

    conv_block: dict

    dense_units: int
    dense_dropout_rate: float

    learning_rate: float
    epochs: int
    patience: int

    model_path: str

@dataclass
class ModelEvaluationConfig:
    evaluation_dir: str
    threshold: float
    class_names: list

class ConfigurationManager:

    def __init__(self):
        with open("config/config.yaml", "r") as f:
            self.config = yaml.safe_load(f)

    def get_data_ingestion_config(self):
        config = self.config["data_ingestion"]

        return DataIngestionConfig(
            raw_data_path=config["raw_data_path"],
            train_data_path=config["train_data_path"],
            val_data_path=config["val_data_path"],
            test_data_path=config["test_data_path"],
            validation_size=config["validation_size"],
            random_state=config["random_state"]
        )
    
    def get_data_transformation_config(self):
        config = self.config["data_transformation"]

        return DataTransformationConfig(
            image_size=tuple(config["image_size"]),
            batch_size=config["batch_size"],
            color_mode=config["color_mode"],
        )

    def get_model_trainer_config(self):
        config = self.config["model_trainer"]
        return ModelTrainerConfig(
            image_size=tuple(config["image_size"]),
            channels=config["channels"],

            conv_block=config["conv_block"],

            dense_units=config["dense_units"],
            dense_dropout_rate=config["dense_dropout_rate"],

            learning_rate=config["learning_rate"],
            epochs=config["epochs"],
            patience=config["patience"],

            model_path=config["model_path"]
        )

    def get_model_evaluation_config(self):
        config = self.config["model_evaluation"]

        return ModelEvaluationConfig(
            evaluation_dir=config["evaluation_dir"],
            threshold=config["threshold"],
            class_names=config["class_names"]
        )