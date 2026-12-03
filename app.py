import tensorflow as tf

from src.configuration import ConfigurationManager
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.logger import logging
from src.components.model_evaluation import ModelEvaluation

def main():

    # STEP 1: Load configurations
    config_manager = ConfigurationManager()

    data_ingestion_config = (
        config_manager.get_data_ingestion_config()
    )

    data_transformation_config = (
        config_manager.get_data_transformation_config()
    )

    # STEP 2: Execute Data Ingestion
    data_ingestion = DataIngestion(
        data_ingestion_config=data_ingestion_config
    )

    ingestion_artifact = data_ingestion.initiate_data_ingestion()

    logging.info("Data Ingestion Completed")

    # STEP 3: Execute Data Transformation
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


    #Model Training
    model_trainer_config = (
        config_manager.get_model_trainer_config()
    )

    model_trainer = ModelTrainer(
        config=model_trainer_config
    )

    model_trainer_artifact = (
        model_trainer.initiate_model_trainer(
            train_dataset=transformation_artifact.train_dataset,
            val_dataset=transformation_artifact.val_dataset
        )
    )

    logging.info("Model training Complete")

    #model evaluation
    model_evaluation_config = (
        config_manager.get_model_evaluation_config()
    )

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


if __name__ == "__main__":
    main()