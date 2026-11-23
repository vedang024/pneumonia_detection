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