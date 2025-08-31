import os 
import dotenv
from utils import initialize_model, setup_peft_model
from trainer import ModelTrainer

# Load environment variables from .env file
dotenv.load_dotenv()


def main():
    # Initialize the model and tokenizer
    model, tokenizer = initialize_model()
    model = setup_peft_model(model)

    # Create a ModelTrainer instance and start training
    trainer = ModelTrainer(model, tokenizer)
    trainer_instance = trainer.setup_trainer()
    trainer_instance.train()

    # Push the trained model to the hub
    model.push_to_hub_gguf(
        "quantumsleeper/RickLlama-3.1-8B",
        tokenizer, 
        token=os.getenv("HUGGINGFACE_TOKEN"),
    )




if __name__ == "__main__":
    main()
