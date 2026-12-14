import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.configuration import DataIngestionConfig
from src.entity.artifact_entity import DataIngestionArtifact
from src.exception import customException
from src.logger import logging


class DataIngestion:

    def __init__(
        self,
        data_ingestion_config: DataIngestionConfig
    ):
        try:
            self.data_ingestion_config = data_ingestion_config

        except Exception as e:
            raise customException(e, sys) from e

    def create_image_dataframe(self, directory_path: Path) -> pd.DataFrame:

        records = []

        class_mapping = {
            "NORMAL": 0,
            "PNEUMONIA": 1
        }

        for class_name, label in class_mapping.items():

            class_directory = directory_path / class_name

            if not class_directory.exists():
                raise FileNotFoundError(
                    f"Directory not found: {class_directory}"
                )

            for image_path in sorted(class_directory.iterdir()):

                if image_path.is_file() and image_path.suffix.lower() in [
                    ".jpg", ".jpeg", ".png"
                ]:

                    records.append({
                        "image_path": str(image_path),
                        "label": label,
                        "class_name": class_name
                    })

        dataframe = pd.DataFrame(records)

        if dataframe.empty:
            raise ValueError(
                f"No images found in {directory_path}"
            )

        return dataframe

    def split_data_as_train_validation(self, dataframe: pd.DataFrame):

        logging.info(
            "Entered split_data_as_train_validation method"
        )

        try:

            if not 0 < self.data_ingestion_config.validation_size < 1:
                raise ValueError(
                    f"validation_size must be between 0 and 1, got {self.data_ingestion_config.validation_size}"
                )

            train_set, val_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.validation_size,
                random_state=self.data_ingestion_config.random_state,
                stratify=dataframe["label"]
            )

            train_set = train_set.copy()
            val_set = val_set.copy()

            train_set["split"] = "train"
            val_set["split"] = "validation"

            os.makedirs(
                os.path.dirname(
                    self.data_ingestion_config.train_data_path
                ) or ".",
                exist_ok=True
            )
            os.makedirs(
                os.path.dirname(
                    self.data_ingestion_config.val_data_path
                ) or ".",
                exist_ok=True
            )

            train_set.to_csv(
                self.data_ingestion_config.train_data_path,
                index=False
            )

            val_set.to_csv(
                self.data_ingestion_config.val_data_path,
                index=False
            )

            logging.info("Training and validation CSV files exported")

            return train_set, val_set

        except Exception as e:
            raise customException(e, sys) from e

    def initiate_data_ingestion(self):

        logging.info("Entered initiate_data_ingestion method")

        try:

            raw_data_path = Path(
                self.data_ingestion_config.raw_data_path
            )

            # Step 1: Read original training and validation images
            original_train_path = raw_data_path / "train"
            original_val_path = raw_data_path / "val"

            train_df = self.create_image_dataframe(
                original_train_path
            )

            val_df = self.create_image_dataframe(
                original_val_path
            )

            # Step 2: Combine original train and validation metadata
            development_df = pd.concat(
                [train_df, val_df],
                ignore_index=True
            )

            # Step 3: Check for duplicate image paths
            if development_df["image_path"].duplicated().any():
                raise ValueError("Duplicate image paths detected")

            logging.info(
                f"Total development images: {len(development_df)}"
            )

            # Step 4: Create new train and validation splits
            train_set, val_set = self.split_data_as_train_validation(
                development_df
            )

            # Step 5: Read original test images without splitting
            test_path = raw_data_path / "test"

            test_set = self.create_image_dataframe(test_path)

            test_set["split"] = "test"

            os.makedirs(
                os.path.dirname(
                    self.data_ingestion_config.test_data_path
                ) or ".",
                exist_ok=True
            )

            test_set.to_csv(
                self.data_ingestion_config.test_data_path,
                index=False
            )

            logging.info(
                f"Test images: {len(test_set)}"
            )

            logging.info("Data ingestion completed successfully")

            data_ingestion_artifact = DataIngestionArtifact(
                train_file_path=self.data_ingestion_config.train_data_path,
                val_file_path=self.data_ingestion_config.val_data_path,
                test_file_path=self.data_ingestion_config.test_data_path
            )

            logging.info(f"Data ingestion artifact: {data_ingestion_artifact}")

            return data_ingestion_artifact

        except Exception as e:
            raise customException(e, sys) from e