from src.logger import logging
from src.configuration import ConfigurationManager
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.model_evaluation import ModelEvaluation

class TrainingPipeline:
    def __init__(self):
        self.config_manager = ConfigurationManager()

    def _validate_configurations(
        self,
        data_transformation_config,
        model_trainer_config
    ):

        expected_channels = DataTransformation.COLOR_MODE_CHANNELS.get(
            str(data_transformation_config.color_mode).lower()
        )

        if expected_channels is None:
            raise ValueError(
                f"Unsupported data_transformation.color_mode: "
                f"{data_transformation_config.color_mode}"
            )

        if data_transformation_config.image_size != model_trainer_config.image_size:
            raise ValueError(
                f"image_size mismatch: "
                f"data_transformation={data_transformation_config.image_size} "
                f"!= model_trainer={model_trainer_config.image_size}"
            )

        if expected_channels != model_trainer_config.channels:
            raise ValueError(
                f"channel mismatch: "
                f"data_transformation color_mode="
                f"{data_transformation_config.color_mode} "
                f"({expected_channels} channels) "
                f"!= model_trainer.channels={model_trainer_config.channels}"
            )

    def initiate_training_pipeline(self):
        logging.info("Starting Training Pipeline")
        data_ingestion_config = (
            self.config_manager.get_data_ingestion_config()
        )
        data_transformation_config = (
            self.config_manager.get_data_transformation_config()
        )
        model_trainer_config = (
            self.config_manager.get_model_trainer_config()
        )
        model_evaluation_config = (
            self.config_manager.get_model_evaluation_config(
                architecture=model_trainer_config.architecture
            )
        )
        self._validate_configurations(
            data_transformation_config,
            model_trainer_config
        )
        data_ingestion = DataIngestion(
            data_ingestion_config=data_ingestion_config
        )

        ingestion_artifact = (
            data_ingestion.initiate_data_ingestion()
        )

        logging.info("Data Ingestion Completed")
        data_transformation = DataTransformation(
            config=data_transformation_config
        )

        transformation_artifact = (
            data_transformation.initiate_data_transformation(
                train_data_path=ingestion_artifact.train_file_path,
                val_data_path=ingestion_artifact.val_file_path,
                test_data_path=ingestion_artifact.test_file_path
            )
        )

        logging.info("Data Transformation Completed")
        model_trainer = ModelTrainer(
            config=model_trainer_config
        )

        model_trainer_artifact = (
            model_trainer.initiate_model_trainer(
                train_dataset=transformation_artifact.train_dataset,
                val_dataset=transformation_artifact.val_dataset
            )
        )

        logging.info("Model Training Completed")

        model_evaluation = ModelEvaluation(
            config=model_evaluation_config
        )

        model_evaluation_artifact = (
            model_evaluation.initiate_model_evaluation(
                model_path=model_trainer_artifact.trained_model_path,
                test_dataset=transformation_artifact.test_dataset,
                training_history=model_trainer_artifact.training_history
            )
        )

        logging.info(f"Model Evaluation Completed: "f"{model_evaluation_artifact.metrics}")
        logging.info("Training Pipeline Completed")

        return {
            "ingestion_artifact": ingestion_artifact,
            "transformation_artifact": transformation_artifact,
            "model_trainer_artifact": model_trainer_artifact,
            "model_evaluation_artifact": model_evaluation_artifact
        }
