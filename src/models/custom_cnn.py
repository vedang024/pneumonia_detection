import tensorflow as tf
from tensorflow.keras import layers, models

class CustomCNN:
    def __init__(self, config):
        self.config = config
        
    def conv_block(self, x, filters, dropout_rate):
        block_config = self.config.conv_block

        for _ in range(block_config["num_conv_layers"]):
            x = layers.Conv2D(
                filters=filters,
                kernel_size=tuple(block_config["kernel_size"]),
                padding=block_config["padding"],
                use_bias=block_config["use_bias"]
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation(
                block_config["activation"]
            )(x)

        if block_config["pooling_type"] == "max":
            x = layers.MaxPooling2D(
                pool_size=tuple(block_config["pooling_size"])
            )(x)
        elif block_config["pooling_type"] == "average":
            x = layers.AveragePooling2D(
                pool_size=tuple(block_config["pooling_size"])
            )(x)
        else:
            raise ValueError(
                f"Unsupported pooling type: {block_config['pooling_type']}"
            )
        x = layers.Dropout(dropout_rate)(x)
        return x

    def build_model(self):
        inputs = layers.Input(
            shape=(
                self.config.image_size[0],
                self.config.image_size[1],
                self.config.channels
            )
        )
        x = inputs
        for block in self.config.conv_block["blocks"]:
            x = self.conv_block(
                x=x,
                filters=block["filters"],
                dropout_rate=block["dropout_rate"]
            )
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(
            self.config.dense_units,
            activation="relu"
        )(x)
        x = layers.Dropout(
            self.config.dense_dropout_rate
        )(x)
        outputs = layers.Dense(
            1,
            activation="sigmoid"
        )(x)
        model = models.Model(
            inputs=inputs,
            outputs=outputs,
            name="custom_cnn"
        )
        return model
