from src.logger import logging
from src.pipelines.prediction_pipeline import PredictionPipeline


if __name__ == "__main__":
    try:
        image_path = "data/raw/test/NORMAL/IM-0003-0001.jpeg"

        pipeline = PredictionPipeline()

        result = pipeline.predict(
            image_path=image_path,
            generate_explanation=True
        )

        print("\nPrediction Result")
        print("-------------------------")
        print(f"Class: {result['predicted_class']}")
        print(
            f"Pneumonia Probability: "
            f"{result['pneumonia_probability']:.4f}"
        )
        print(
            f"Normal Probability: "
            f"{result['normal_probability']:.4f}"
        )

        if "visualization_path" in result:
            print(
                f"Grad-CAM: {result['visualization_path']}"
            )

    except Exception:
        logging.exception("Prediction Failed")
        raise