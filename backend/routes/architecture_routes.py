from fastapi import APIRouter

router = APIRouter(
    prefix="/api",
    tags=["Architectures"]
)


@router.get("/architectures")
async def get_architectures():
    architectures = [
        {
            "id": "custom_cnn",
            "name": "Custom CNN",
            "type": "Custom Deep Learning Model"
        },
        {
            "id": "resnet50",
            "name": "ResNet50",
            "type": "Transfer Learning"
        },
        {
            "id": "densenet121",
            "name": "DenseNet121",
            "type": "Transfer Learning"
        },
        {
            "id": "efficientnetb0",
            "name": "EfficientNetB0",
            "type": "Transfer Learning"
        }
    ]

    return {
        "status": "success",
        "total": len(architectures),
        "architectures": architectures
    }
