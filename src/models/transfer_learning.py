import tensorflow as tf
from tensorflow.keras import layers, models

class TransferLearningModel:
    def __init__(self, config, architecture):
        self.config = config
        self.architecture = architecture.lower()
        self.architecture_config = getattr(config,self.architecture)

    def get_backbone(self, inputs):
        weights = self.architecture_config["weights"]
        if self.architecture == "resnet50":
            backbone = tf.keras.applications.ResNet50(
                include_top=False,
                weights=weights,
                input_shape=(
                    self.config.image_size[0],
                    self.config.image_size[1],
                    3
                )
            )
            preprocess_input = (
                tf.keras.applications.resnet50.preprocess_input
            )
        elif self.architecture == "densenet121":
            backbone = tf.keras.applications.DenseNet121(
                include_top=False,
                weights=weights,
                input_shape=(
                    self.config.image_size[0],
                    self.config.image_size[1],
                    3
                )
            )
            preprocess_input = (
                tf.keras.applications.densenet.preprocess_input
            )
        elif self.architecture == "efficientnetb0":
            backbone = tf.keras.applications.EfficientNetB0(
                include_top=False,
                weights=weights,
                input_shape=(
                    self.config.image_size[0],
                    self.config.image_size[1],
                    3
                )
            )
            preprocess_input = None

        else:
            raise ValueError(
                f"Unsupported architecture: {self.architecture}"
            )

        backbone.trainable = (
            self.architecture_config["trainable"]
        )

        if preprocess_input is not None:
            inputs = layers.Lambda(
                preprocess_input,
                name="preprocessing"
            )(inputs)
        return backbone, inputs

    def build_model(self):
        inputs = layers.Input(
            shape=(
                self.config.image_size[0],
                self.config.image_size[1],
                1
            )
        )

        x = layers.Rescaling(
            255.0,
            name="restore_pixel_range"
        )(inputs)

        # Convert grayscale to RGB
        x = layers.Concatenate(
            axis=-1,
            name="grayscale_to_rgb"
        )([x, x, x])

        backbone, x = self.get_backbone(x)
        x = backbone(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(
            self.architecture_config["dense_units"],
            activation="relu"
        )(x)
        x = layers.Dropout(
            self.architecture_config["dropout_rate"]
        )(x)
        outputs = layers.Dense(
            1,
            activation="sigmoid"
        )(x)

        model = models.Model(
            inputs=inputs,
            outputs=outputs,
            name=self.architecture
        )
        return model