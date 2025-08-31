from datasets import load_dataset
from transformers import TrainingArguments
from transformers import DataCollatorForLanguageModeling
from trl import SFTTrainer
from config import MAX_SEQ_LENGTH, TRAINING_ARGS
from exceptions import UnslothNotInstalledError

try:
    from unsloth import standardize_sharegpt, apply_chat_template, is_bfloat16_supported  # type: ignore
except ImportError:
    raise UnslothNotInstalledError


class ModelTrainer:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def _load_dataset(self):
        dataset = load_dataset(
            "quantumsleeper/rick_and_morty_conversations_cleaned", 
            split="train"
        )
        return standardize_sharegpt(dataset)

    def _prepare_dataset(self, dataset):
        chat_template = """<|im_start|>system
                            {SYSTEM}<|im_end|>
                            <|im_start|>user
                            {INPUT}<|im_end|>
                            <|im_start|>assistant
                            {OUTPUT}<|im_end|>"""
                            
        return apply_chat_template(
            dataset, 
            tokenizer=self.tokenizer, 
            chat_template=chat_template
        )

    def setup_trainer(self):
        """Set up the SFTTrainer with the model and dataset."""
        dataset = self._load_dataset()
        processed_dataset = self._prepare_dataset(dataset)

        # Set up the data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # Disable masked language modeling for causal models
            mlm_probability=0.0
        )

        training_args = TrainingArguments(
            **TRAINING_ARGS,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
        )

        return SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=processed_dataset,
            data_collator=data_collator,
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LENGTH,
            dataset_num_proc=2,
            packing=True,
            args=training_args,
        )