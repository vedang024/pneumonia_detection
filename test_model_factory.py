from src.configuration import ConfigurationManager
from src.models.model_factory import ModelFactory


configuration_manager = ConfigurationManager()

config = configuration_manager.get_model_trainer_config()

model_factory = ModelFactory(
    config=config
)

model = model_factory.create_model()

print("Selected architecture:", config.architecture)
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Total parameters:", model.count_params())

model.summary()