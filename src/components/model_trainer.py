import os
import sys
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models

from src.configuration import ModelTrainerConfig
from src.models.custom_cnn import CustomCNN
from src.entity.artifact_entity import ModelTrainerArtifact
from src.models.model_factory import ModelFactory
from src.exception import customException
from src.logger import logging

class ModelTrainer:
    def __init__(self,config: ModelTrainerConfig):
        self.config=config
    
    def build_model(self):
        model_factory = ModelFactory(
            config=self.config
        )
        model = model_factory.create_model()
        return model

    def compile_model(self, model):
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.config.learning_rate
            ),

            loss="binary_crossentropy",

            metrics=[
                tf.keras.metrics.BinaryAccuracy(
                    name="accuracy"
                ),

                tf.keras.metrics.Precision(
                    name="precision"
                ),

                tf.keras.metrics.Recall(
                    name="recall"
                ),

                tf.keras.metrics.AUC(
                    name="roc_auc"
                ),

                tf.keras.metrics.AUC(
                    curve="PR",
                    name="pr_auc"
                )
            ]
        )

        return model

    def calculate_class_weights(self, train_ds):

        labels = []

        for _, batch_labels in train_ds:
            labels.extend(
                batch_labels.numpy().reshape(-1).tolist()
            )

        labels = np.asarray(labels).astype(int)

        classes, counts = np.unique(
            labels,
            return_counts=True
        )

        if len(classes) != 2 or np.any(counts == 0):
            raise ValueError(
                "Training dataset must contain both classes 0 and 1."
            )

        total_samples = len(labels)
        number_of_classes = len(classes)

        class_weights = {
            int(class_label): float(
                total_samples / (number_of_classes * count)
            )
            for class_label, count in zip(classes, counts)
        }

        logging.info(f"Class weights: {class_weights}")

        return class_weights


    def get_callbacks(self):

        os.makedirs(
            os.path.dirname(self.config.model_path) or ".",
            exist_ok=True
        )

        callbacks = [

            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.config.patience,
                restore_best_weights=True
            ),

            tf.keras.callbacks.ModelCheckpoint(
                filepath=self.config.model_path,
                monitor="val_loss",
                save_best_only=True
            )
        ]

        return callbacks


    def initiate_model_trainer(
        self,
        train_dataset,
        val_dataset
    ):

        try:

            if self.config.epochs <= 0:
                raise ValueError(f"epochs must be > 0, got {self.config.epochs}")
            if self.config.patience < 0:
                raise ValueError(f"patience must be >= 0, got {self.config.patience}")

            logging.info("Starting Model Training")

            # Build CNN
            model = self.build_model()

            # Compile CNN
            model = self.compile_model(model)

            model.summary()

            # Calculate class weights
            class_weights = self.calculate_class_weights(
                train_dataset
            )

            # Get callbacks
            callbacks = self.get_callbacks()

            # Train model
            history = model.fit(
                train_dataset,
                validation_data=val_dataset,
                epochs=self.config.epochs,
                class_weight=class_weights,
                callbacks=callbacks
            )

            val_losses = history.history.get("val_loss", [])
            if not val_losses or not np.any(np.isfinite(val_losses)):
                raise ValueError(
                    "Training produced no finite validation loss; model checkpoint was not saved."
                )

            if not os.path.exists(self.config.model_path):
                model.save(self.config.model_path)

            logging.info("Model Training Completed")

            return ModelTrainerArtifact(
                trained_model_path=self.config.model_path,
                training_history=history.history
            )

        except Exception as e:

            logging.error(
                "Error occurred during Model Training"
            )

            raise customException(e, sys) from e

