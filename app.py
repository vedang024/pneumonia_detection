from src.logger import logging
from src.pipelines.training_pipeline import TrainingPipeline

def main():
    training_pipeline = TrainingPipeline()
    training_pipeline.initiate_training_pipeline()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.exception("Training Pipeline Failed")
        raise e
