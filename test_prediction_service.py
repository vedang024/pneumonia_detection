
from backend.services.prediction_service import PredictionService


service = PredictionService()

image_path = (
    "data/raw/test/NORMAL/IM-0003-0001.jpeg"
)

# First prediction: initializes and loads Custom CNN
result1 = service.predict(
    image_path=image_path,
    architecture="custom_cnn"
)

print("First Prediction:")
print(result1)


# Second prediction: should reuse the loaded pipeline
result2 = service.predict(
    image_path=image_path,
    architecture="custom_cnn"
)

print("\nSecond Prediction:")
print(result2)


# Check caching
print(
    "\nCached architectures:",
    list(service._pipelines.keys())
)
