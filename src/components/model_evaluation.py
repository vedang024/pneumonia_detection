import os,sys,json
import numpy as np,tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay
)

from src.configuration import ModelEvaluationConfig
from src.entity.artifact_entity import ModelEvaluationArtifact
from src.exception import customException
from src.logger import logging
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input



class ModelEvaluation:

    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

        os.makedirs(
            self.config.evaluation_dir,
            exist_ok=True
        )

    def plot_training_history(self, training_history):
        if not isinstance(training_history, dict) or not training_history:
            raise ValueError("training_history must be a non-empty dictionary.")

        loss_path = os.path.join(
            self.config.evaluation_dir,
            "loss_curve.png"
        )

        accuracy_path = os.path.join(
            self.config.evaluation_dir,
            "accuracy_curve.png"
        )

        # Training vs Validation Loss
        plt.figure(figsize=(8, 5))

        for key, label in [("loss", "Training Loss"), ("val_loss", "Validation Loss")]:
            values = training_history.get(key)
            if values:
                plt.plot(
                    values,
                    label=label,
                    marker="o" if len(values) == 1 else None
                )

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training vs Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(loss_path, dpi=300)
        plt.close()

        # Training vs Validation Accuracy
        plt.figure(figsize=(8, 5))

        for key, label in [("accuracy", "Training Accuracy"), ("val_accuracy", "Validation Accuracy")]:
            values = training_history.get(key)
            if values:
                plt.plot(
                    values,
                    label=label,
                    marker="o" if len(values) == 1 else None
                )

        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Training vs Validation Accuracy")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(accuracy_path, dpi=300)
        plt.close()

        return loss_path, accuracy_path

    def evaluate_model(self, model_path, test_dataset):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained model not found at: {model_path}")

        if not 0.0 <= self.config.threshold <= 1.0:
            raise ValueError(
                f"Evaluation threshold must be between 0.0 and 1.0, got {self.config.threshold}"
            )

        logging.info("Loading trained CNN model")

        model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                "preprocess_input": preprocess_input
            }
        )

        # Extract actual labels from the test dataset
        label_batches = [
            labels.numpy().reshape(-1)
            for _, labels in test_dataset
        ]
        if not label_batches:
            raise ValueError("Test dataset is empty.")

        y_true = np.concatenate(label_batches).astype(int)

        # Evaluate using Keras metrics
        keras_metrics = model.evaluate(
            test_dataset,
            verbose=1,
            return_dict=True
        )

        y_prob = model.predict(
            test_dataset,
            verbose=1
        ).reshape(-1)

        # Convert probabilities into binary predictions
        y_pred = (
            y_prob >= self.config.threshold
        ).astype(int)

        if len(y_true) != len(y_prob):
            raise ValueError(
                "Mismatch between actual labels and predictions."
            )

        # Classification metrics
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(
                precision_score(y_true, y_pred, zero_division=0)
            ),
            "recall": float(
                recall_score(y_true, y_pred, zero_division=0)
            ),
            "f1_score": float(
                f1_score(y_true, y_pred, zero_division=0)
            ),
            "threshold": float(self.config.threshold),
            "test_samples": int(len(y_true))
        }

        # AUC metrics require both classes to be present
        if len(np.unique(y_true)) == 2:
            metrics["roc_auc"] = float(
                roc_auc_score(y_true, y_prob)
            )

            metrics["pr_auc"] = float(
                average_precision_score(y_true, y_prob)
            )
        else:
            metrics["roc_auc"] = None
            metrics["pr_auc"] = None

        # Include the metrics returned by Keras
        metrics["keras_test_metrics"] = {
            key: float(value)
            for key, value in keras_metrics.items()
        }

        return y_true, y_pred, y_prob, metrics

    def plot_confusion_matrix(self, y_true, y_pred):

        path = os.path.join(
            self.config.evaluation_dir,
            "confusion_matrix.png"
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=self.config.class_names
        )

        fig, ax = plt.subplots(figsize=(7, 6))

        display.plot(
            cmap="Blues",
            values_format="d",
            ax=ax,
            colorbar=False
        )

        ax.set_title("Test Set Confusion Matrix")

        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)

        return path

    def plot_roc_curve(self, y_true, y_prob):

        path = os.path.join(
            self.config.evaluation_dir,
            "roc_curve.png"
        )

        if len(np.unique(y_true)) < 2:
            logging.warning(
                "ROC curve cannot be generated because "
                "the test set contains only one class."
            )
            return None

        fpr, tpr, _ = roc_curve(y_true, y_prob)

        auc_score = roc_auc_score(y_true, y_prob)

        plt.figure(figsize=(8, 5))

        plt.plot(
            fpr,
            tpr,
            label=f"ROC Curve (AUC = {auc_score:.4f})"
        )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Random Classifier"
        )

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=300)
        plt.close()

        return path

    def plot_precision_recall_curve(self, y_true, y_prob):

        path = os.path.join(
            self.config.evaluation_dir,
            "precision_recall_curve.png"
        )

        if len(np.unique(y_true)) < 2:
            logging.warning(
                "Precision-Recall curve cannot be generated "
                "because the test set contains only one class."
            )
            return None

        precision, recall, _ = precision_recall_curve(
            y_true,
            y_prob
        )

        pr_auc = average_precision_score(
            y_true,
            y_prob
        )

        plt.figure(figsize=(8, 5))

        plt.plot(
            recall,
            precision,
            label=f"PR Curve (AP = {pr_auc:.4f})"
        )

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=300)
        plt.close()

        return path

    def initiate_model_evaluation(
        self,
        model_path,
        test_dataset,
        training_history
    ):

        try:

            if len(self.config.class_names) != 2:
                raise ValueError(
                    f"Expected 2 class_names, got {self.config.class_names}"
                )

            logging.info("Starting model evaluation")

            # 1. Training history plots
            loss_path, accuracy_path = (
                self.plot_training_history(training_history)
            )

            # 2. Test-set predictions and metrics
            y_true, y_pred, y_prob, metrics = (
                self.evaluate_model(
                    model_path=model_path,
                    test_dataset=test_dataset
                )
            )

            # 3. Confusion matrix
            confusion_matrix_path = (
                self.plot_confusion_matrix(
                    y_true,
                    y_pred
                )
            )

            # 4. ROC curve
            roc_curve_path = self.plot_roc_curve(
                y_true,
                y_prob
            )

            # 5. Precision-Recall curve
            pr_curve_path = self.plot_precision_recall_curve(
                y_true,
                y_prob
            )

            # 6. Classification report
            report = classification_report(
                y_true,
                y_pred,
                labels=[0, 1],
                target_names=self.config.class_names,
                zero_division=0
            )

            report_path = os.path.join(
                self.config.evaluation_dir,
                "classification_report.txt"
            )

            with open(report_path, "w", encoding="utf-8") as file:
                file.write(report)

            # 7. Save metrics as JSON
            metrics_path = os.path.join(
                self.config.evaluation_dir,
                "metrics.json"
            )

            with open(metrics_path, "w", encoding="utf-8") as file:
                json.dump(metrics, file, indent=4)

            logging.info("Model evaluation completed successfully")

            return ModelEvaluationArtifact(
                metrics_file_path=metrics_path,
                classification_report_file_path=report_path,
                loss_curve_path=loss_path,
                accuracy_curve_path=accuracy_path,
                confusion_matrix_path=confusion_matrix_path,
                roc_curve_path=roc_curve_path,
                precision_recall_curve_path=pr_curve_path,
                metrics=metrics
            )

        except Exception as e:
            raise customException(e, sys) from e
