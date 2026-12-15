import tensorflow as tf
import numpy as np

class GradCAM:
    def __init__(self, model, layer_name=None):
        self.model = model
        self.layer_name = layer_name
        if self.layer_name is None:
            self.layer_name = self._find_last_conv_layer()
        self.grad_model = self._build_grad_model()

    def _find_last_conv_layer(self):
        for layer in reversed(self.model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer.name

        raise ValueError("No Conv2D layer found in the model.")

    def _build_grad_model(self):
        target_layer = self.model.get_layer(self.layer_name)
        return tf.keras.models.Model(
            inputs=self.model.inputs,
            outputs=[
                target_layer.output,
                self.model.output
            ]
        )

    def generate_heatmap(self, image, class_index=None):
        image = tf.convert_to_tensor(image, dtype=tf.float32)
        if len(image.shape) == 3:
            image = tf.expand_dims(image, axis=0)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(
                image,
                training=False
            )
            if class_index is None:
                class_index = tf.cast(
                    predictions[0, 0] >= 0.5,
                    tf.int32
                )
            if class_index == 1:
                class_score = predictions[:, 0]
            else:
                class_score = 1.0 - predictions[:, 0]

        gradients = tape.gradient(
            class_score,
            conv_outputs
        )
        if gradients is None:
            raise ValueError(
                "Gradients could not be calculated. "
                "Check the selected convolutional layer."
            )

        pooled_gradients = tf.reduce_mean(
            gradients,
            axis=(0, 1, 2)
        )

        conv_outputs = conv_outputs[0]
        weighted_features = (
            conv_outputs * pooled_gradients
        )
        heatmap = tf.reduce_sum(
            weighted_features,
            axis=-1
        )
        heatmap = tf.maximum(heatmap, 0)
        max_value = tf.reduce_max(heatmap)
        heatmap = tf.math.divide_no_nan(
            heatmap,
            max_value
        )
        return heatmap.numpy() 