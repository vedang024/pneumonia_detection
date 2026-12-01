from dataclasses import dataclass
import tensorflow as tf

@dataclass
class DataIngestionArtifact:
    train_file_path: str
    val_file_path: str
    test_file_path: str

@dataclass
class DataTransformationArtifact:
    train_dataset: tf.data.Dataset
    val_dataset: tf.data.Dataset
    test_dataset: tf.data.Dataset
    train_samples: int
    val_samples: int
    test_samples: int


@dataclass
class ModelTrainerArtifact:
    trained_model_path: str
    training_history: dict
