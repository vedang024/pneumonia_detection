import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


class GradCAMVisualizer:
    def __init__(self, alpha=0.4, colormap="jet"):
        self.alpha = alpha
        self.colormap = colormap

    def resize_heatmap(self, heatmap, image_shape):
        heatmap = tf.convert_to_tensor(
            heatmap,
            dtype=tf.float32
        )
        heatmap = tf.expand_dims(heatmap, axis=-1)
        heatmap = tf.image.resize(
            heatmap,
            image_shape[:2]
        )
        return tf.squeeze(heatmap).numpy()

    def create_visualization(
        self,
        image,
        heatmap,
        output_path,
        predicted_class=None,
        confidence=None
    ):

        image = np.squeeze(image)
        original_image = np.stack(
            [image, image, image],
            axis=-1
        )

        heatmap = self.resize_heatmap(
            heatmap,
            image.shape
        )

        heatmap = np.clip(heatmap, 0, 1)
        colormap = plt.get_cmap(self.colormap)

        colored_heatmap = colormap(heatmap)[..., :3]
        overlay = (
            (1 - self.alpha) * original_image
            + self.alpha * colored_heatmap
        )
        overlay = np.clip(overlay, 0, 1)
        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        fig, axes = plt.subplots(
            1, 3,
            figsize=(18, 6)
        )

        axes[0].imshow(
            image,
            cmap="gray"
        )
        axes[0].set_title("Original X-ray")

        axes[1].imshow(
            heatmap,
            cmap=self.colormap
        )
        axes[1].set_title("Grad-CAM Heatmap")

        axes[2].imshow(overlay)
        axes[2].set_title("Grad-CAM Overlay")

        for axis in axes:
            axis.axis("off")

        if predicted_class is not None:
            title = f"Predicted Class: {predicted_class}"

            if confidence is not None:
                title += f" | Pneumonia Probability: {confidence:.4f}"

            fig.suptitle(title, fontsize=14)

        plt.tight_layout()

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Grad-CAM visualization saved at: {output_path}")