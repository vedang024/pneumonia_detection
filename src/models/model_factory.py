from src.models.custom_cnn import CustomCNN
from src.models.transfer_learning import TransferLearningModel

class ModelFactory:
    def __init__(self, config):
        self.config = config

    def create_model(self):
        architecture = self.config.architecture.lower()
        if architecture == "custom_cnn":
            model_builder = CustomCNN(
                config=self.config
            )
            model = model_builder.build_model()
        elif architecture in [
            "resnet50",
            "densenet121",
            "efficientnetb0"
        ]:
            model_builder = TransferLearningModel(
                config=self.config,
                architecture=architecture
            )
            model = model_builder.build_model()
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
        
        return model
