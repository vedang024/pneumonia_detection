from dataclasses import dataclass
import tensorflow as tf
from typing import Optional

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

@dataclass
class ModelEvaluationArtifact:
    metrics_file_path: str
    classification_report_file_path: str
    loss_curve_path: str
    accuracy_curve_path: str
    confusion_matrix_path: str
    roc_curve_path: Optional[str]
    precision_recall_curve_path: Optional[str]
    metrics: dict
