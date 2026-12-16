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
    architecture: str
    image_size: tuple
    channels: int
    conv_block: dict
    dense_units: int
    dense_dropout_rate: float
    learning_rate: float
    epochs: int
    patience: int
    model_path: str
    resnet50: dict
    densenet121: dict
    efficientnetb0: dict
    custom_cnn: dict


@dataclass
class ModelEvaluationConfig:
    evaluation_dir: str
    threshold: float
    class_names: list


@dataclass
class PredictionConfig:
    model_path: str
    image_size: tuple
    color_mode: str
    threshold: float
