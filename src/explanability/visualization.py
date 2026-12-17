import os
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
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
        if image.ndim == 2:
            original_image = np.stack(
                [image, image, image],
                axis=-1
            )
            display_cmap = "gray"
        elif image.ndim == 3:
            original_image = image[..., :3]
            display_cmap = None
        else:
            raise ValueError(f"Unsupported image shape for visualization: {image.shape}")

        if original_image.max() > 1.0:
            original_image = original_image.astype("float32") / 255.0

        heatmap = self.resize_heatmap(
            heatmap,
            original_image.shape
        )

        heatmap = np.clip(heatmap, 0, 1)
        colormap = plt.get_cmap(self.colormap)

        colored_heatmap = colormap(heatmap)[..., :3]
        overlay = (
            (1 - self.alpha) * original_image
            + self.alpha * colored_heatmap
        )
        overlay = np.clip(overlay, 0, 1)
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        fig, axes = plt.subplots(
            1, 3,
            figsize=(18, 6)
        )

        axes[0].imshow(
            original_image if display_cmap is None else image,
            cmap=display_cmap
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
            fig.tight_layout(rect=[0, 0, 1, 0.92])
        else:
            fig.tight_layout()

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Grad-CAM visualization saved at: {output_path}")