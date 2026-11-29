import tensorflow as tf

from src.configuration import ConfigurationManager
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation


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

    print("\nData Ingestion Completed")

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

    print("\nData Transformation Completed")

if __name__ == "__main__":
    main()