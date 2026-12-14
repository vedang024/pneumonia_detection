import os
import sys

import pandas as pd
from collections import Counter
from src.configuration import DataTransformationConfig
from src.exception.exception import customException
from src.logger.logging import logging
from src.entity.artifact_entity import DataTransformationArtifact
import tensorflow as tf
from PIL import Image

class DataTransformation:
    COLOR_MODE_CHANNELS = {
        "grayscale": 1,
        "rgb": 3,
        "rgba": 4,
    }

    def __init__(self, config: DataTransformationConfig):
        self.config = config
        self.AUTOTUNE = tf.data.AUTOTUNE

    def _get_channels(self) -> int:
        color_mode = str(self.config.color_mode).lower()
        if color_mode not in self.COLOR_MODE_CHANNELS:
            raise ValueError(
                f"Unsupported color_mode '{self.config.color_mode}'. "
                f"Supported modes: {list(self.COLOR_MODE_CHANNELS.keys())}"
            )
        return self.COLOR_MODE_CHANNELS[color_mode]

    def get_image_dimension(self,path):
        with Image.open(path) as img:
            return img.size

    def get_image_modes(self,dataframe):
        image_modes=[]
        for path in dataframe["image_path"]:
            with Image.open(path) as img:
                image_modes.append(img.mode)  
        return image_modes


    def create_dataset(self, dataframe, dataset_name):
        if dataframe.empty:
            raise ValueError(f"{dataset_name} dataframe is empty.")

        channels = self._get_channels()
        image_paths = dataframe["image_path"].values
        labels = dataframe["label"].values

        dataset = tf.data.Dataset.from_tensor_slices(
            (image_paths, labels)
        )

        if dataset_name == "train":
            dataset = dataset.shuffle(
                buffer_size=len(dataframe),
                reshuffle_each_iteration=True
            )

        def load_image(path, label):
            image = tf.io.read_file(path)
            image = tf.io.decode_image(
                image,
                channels=channels,
                expand_animations=False
            )
            image.set_shape([None, None, channels])
            image = tf.image.resize(
                image,
                self.config.image_size
            )

            return image, label

        dataset = dataset.map(
            load_image,
            num_parallel_calls=self.AUTOTUNE
        )
        dataset = dataset.batch(
            self.config.batch_size
        )
        normalization_layer = tf.keras.layers.Rescaling(1. / 255)
        dataset = dataset.map(
            lambda x, y: (normalization_layer(x), y),
            num_parallel_calls=self.AUTOTUNE
        )
        dataset = dataset.prefetch(
            buffer_size=self.AUTOTUNE
        )

        return dataset
    
    def initiate_data_transformation(
        self, train_data_path: str, test_data_path: str,val_data_path:str
    ):
        try:
            logging.info("Starting Data Transformation")

            train_data = pd.read_csv(train_data_path)
            val_data = pd.read_csv(val_data_path)
            test_data = pd.read_csv(test_data_path)

            logging.info("Train, Validation and Test Data Loaded")

            for name, df in [("train", train_data), ("validation", val_data), ("test", test_data)]:
                if df.empty:
                    raise ValueError(f"{name} dataset CSV is empty.")
                missing_cols = {"image_path", "label"} - set(df.columns)
                if missing_cols:
                    raise ValueError(f"{name} dataset CSV missing columns: {missing_cols}")

            image_modes = self.get_image_modes(train_data)

            logging.info(f"Image modes: {Counter(image_modes)}")

            train_ds = self.create_dataset(train_data, "train")
            val_ds = self.create_dataset(val_data, "validation")
            test_ds = self.create_dataset(test_data, "test")

            logging.info("TensorFlow datasets created successfully")

            return DataTransformationArtifact(
                train_dataset=train_ds,
                val_dataset=val_ds,
                test_dataset=test_ds,
                train_samples=len(train_data),
                val_samples=len(val_data),
                test_samples=len(test_data)
            )

        except Exception as e:
            logging.error("Error occurred during Data Transformation")
            raise customException(e, sys) from e