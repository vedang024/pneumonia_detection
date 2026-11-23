import sys

from src.configuration import ConfigurationManager
from src.components.data_ingestion import DataIngestion
from src.exception import customException
from src.logger import logging


def main():

    try:
        logging.info("Starting Healthcare AI Pipeline")

        # Step 1: Load configuration
        config_manager = ConfigurationManager()

        data_ingestion_config = (
            config_manager.get_data_ingestion_config()
        )

        logging.info("Configuration loaded successfully")

        # Step 2: Initialize data ingestion
        data_ingestion = DataIngestion(
            data_ingestion_config=data_ingestion_config
        )

        # Step 3: Execute data ingestion
        data_ingestion_artifact = (
            data_ingestion.initiate_data_ingestion()
        )

        logging.info("Data ingestion completed successfully")

        # Step 4: Display generated artifact paths
        print("\n========== DATA INGESTION RESULTS ==========")

        print(
            f"Training CSV: {data_ingestion_artifact.train_file_path}"
        )

        print(
            f"Validation CSV: {data_ingestion_artifact.val_file_path}"
        )

        print(
            f"Testing CSV: {data_ingestion_artifact.test_file_path}"
        )

        # Step 5: Verify generated CSV files
        import pandas as pd

        datasets = {
            "TRAIN": pd.read_csv(
                data_ingestion_artifact.train_file_path
            ),
            "VALIDATION": pd.read_csv(
                data_ingestion_artifact.val_file_path
            ),
            "TEST": pd.read_csv(
                data_ingestion_artifact.test_file_path
            )
        }

        print("\n========== DATASET SUMMARY ==========")

        for dataset_name, dataframe in datasets.items():

            print(f"\n{dataset_name} DATASET")

            print(f"Total images: {len(dataframe)}")

            print("\nClass distribution:")

            print(
                dataframe["class_name"].value_counts()
            )

            print("\nLabel distribution:")

            print(
                dataframe["label"].value_counts().sort_index()
            )

        logging.info("Healthcare AI Pipeline executed successfully")

    except Exception as e:

        logging.error("Error occurred while running the pipeline")

        raise customException(e, sys) from e


if __name__ == "__main__":
    main()