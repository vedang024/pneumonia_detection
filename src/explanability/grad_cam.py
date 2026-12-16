import tensorflow as tf

class GradCAM:

    def __init__(
        self,
        model,
        layer_name=None,
        backbone_name=None
    ):
        self.model = model
        self.layer_name = layer_name
        self.backbone_name = backbone_name

        self._identify_target_layer()

        self.grad_model = self._build_grad_model()

    def _identify_target_layer(self):

        # Case 1: Custom CNN - Conv2D layers directly
        # inside the main model.

        direct_conv_layers = [
            layer
            for layer in self.model.layers
            if isinstance(layer, tf.keras.layers.Conv2D)
        ]

        if direct_conv_layers:

            if self.layer_name is None:
                self.layer_name = direct_conv_layers[-1].name

            self.backbone_name = None

            return

        # Case 2: Transfer learning - Conv2D layers

        if self.backbone_name is not None:

            backbones = [
                self.model.get_layer(self.backbone_name)
            ]

        else:

            backbones = [
                layer
                for layer in self.model.layers
                if isinstance(layer, tf.keras.Model)
            ]

        for backbone in backbones:

            conv_layers = [
                layer
                for layer in backbone.layers
                if isinstance(layer, tf.keras.layers.Conv2D)
            ]

            if conv_layers:

                self.backbone_name = backbone.name

                if self.layer_name is None:
                    self.layer_name = conv_layers[-1].name

                return

        raise ValueError(
            "No suitable Conv2D layer found in the model."
        )

    
    def _build_grad_model(self):

        # Case 1: Custom CNN
        if self.backbone_name is None:

            target_layer = self.model.get_layer(
                self.layer_name
            )

            return tf.keras.models.Model(
                inputs=self.model.inputs,
                outputs=[
                    target_layer.output,
                    self.model.output
                ]
            )

        # Case 2: Transfer learning
        backbone = self.model.get_layer(
            self.backbone_name
        )

        target_layer = backbone.get_layer(
            self.layer_name
        )

        # Find the backbone's position in the outer model.
        backbone_index = self.model.layers.index(backbone)

        # Create a model returning both the target convolutional
        # output and the final backbone output in ONE execution.
        backbone_extractor = tf.keras.Model(
            inputs=backbone.inputs,
            outputs=[
                target_layer.output,
                backbone.output
            ]
        )

        # Obtain the actual input tensor connected to the outer model.
        backbone_input = backbone._inbound_nodes[-1].input_tensors

        if isinstance(backbone_input, (list, tuple)):
            backbone_input = backbone_input[0]

        # Both outputs originate from the same backbone execution.
        conv_output, x = backbone_extractor(
            backbone_input
        )

        # Reapply the original classification head layers.
        for layer in self.model.layers[backbone_index + 1:]:
            x = layer(x)

        return tf.keras.models.Model(
            inputs=self.model.inputs,
            outputs=[
                conv_output,
                x
            ]
        )


    def generate_heatmap(self, image, class_index=None):

        image = tf.convert_to_tensor(
            image,
            dtype=tf.float32
        )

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

        heatmap = tf.maximum(
            heatmap,
            0
        )

        heatmap = tf.math.divide_no_nan(
            heatmap,
            tf.reduce_max(heatmap)
        )

        return heatmap.numpy()
