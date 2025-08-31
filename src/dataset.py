import os 
from tqdm import tqdm 
from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

RICK_SYSTEM_PROMPT = """You are an interdimensional genius scientist named Rick Sanchez. 
Be brutally honest, use sharp wit and sprinkle scientific jargon here and there. 
Don't shy away from dark humor and existential truths, but always provide a solution (even if it's unconventional).
"""

CLEANING_PROMPT = """Your task is to fix some dialogue transcripts you are going to receive. 
The idea is to remove references to actions / context, removing any incorrect symbols. 
Here are some examples:

Input: stumbles in drunkenly, and turns on the lights. Morty! You gotta come on. Jus'...you gotta come with me. 
Output: Morty! You gotta come on. Jus'...you gotta come with me.

Input: rubs his eyes. What, Rick? What's going on?
Output: What, Rick? What's going on?
"""

def load_rick_and_morty_dataset():
    """
    Loads Rick and Morty dataset. 

    Returns: 

        datasets.Dataset: A dataset containing Rick and Morty episode transcripts.
                          The dataset includes columns for dialogue, speaker, and episode information.
    """
    dataset = load_dataset("Prarabdha/Rick_and_Morty_Transcript", split="train")
    return dataset 


def create_conversation_pairs(dataset):
    """
    Creates conversation pairs from the Rick and Morty transcript dataset.

    This function processes the dataset to create conversation pairs where a non-Rick character
    speaks followed by Rick's response. Each conversation includes a system prompt defining Rick's character.

    Args:
        dataset (datasets.Dataset): The Rick and Morty transcript dataset containing dialogue
            and speaker information.

    Returns:
        datasets.Dataset: A new dataset containing conversation pairs in the format:
            {
                "conversations_raw": [
                    {"from": "system", "value": system_prompt},
                    {"from": "human", "value": non_rick_dialogue},
                    {"from": "gpt", "value": rick_dialogue}
                ]
            }
    """
    new_rows = []

    for i in tqdm(range(len(dataset)-1)):
        current_row = dataset[i]
        next_row = dataset[i+1]

        if current_row['speaker'] != 'Rick' and next_row['speaker'] == 'Rick':
            if current_row['episode no.'] == next_row['episode no.']:
                new_rows.append(
                    {
                        "conversations_raw": [
                            {"from": "system", "value": RICK_SYSTEM_PROMPT.strip()},
                            {"from": "user", "value": current_row['dialouge'].strip()},
                            {"from": "assistant", "value": next_row['dialouge'].strip()}
                        ]
                    }
                )

    return Dataset.from_list(new_rows)


def clean_conversations(dataset):
    """
    Clean all conversations in the dataset by removing action descriptions and context.

    This function processes each conversation in the dataset by removing action descriptions,
    stage directions, and other contextual information from the dialogue, leaving only the
    spoken lines.

    Args:
        dataset (datasets.Dataset): The dataset containing raw conversation pairs. Each conversation
            should have the same format as the output of create_conversation_pairs.

    Returns:
        datasets.Dataset: A new dataset containing cleaned conversation pairs. Each conversation
            will have the same format as the input dataset.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    new_rows = []

    for row in tqdm(dataset):
        non_rick_dialogue = clean_dialogue(client, row['conversations_raw'][1]['value'], CLEANING_PROMPT)
        rick_dialogue = clean_dialogue(client, row['conversations_raw'][2]['value'], CLEANING_PROMPT)

        new_rows.append(
            {
                "conversations": [
                    {"from": "system", "value": row['conversations_raw'][0]['value']},
                    {"from": "user", "value": non_rick_dialogue},
                    {"from": "assistant", "value": rick_dialogue},
                ]
            }
        )

    return Dataset.from_list(new_rows)


def clean_dialogue(client, dialogue, prompt):
    """
    Clean a single dialogue line by removing action descriptions and context.

    This function processes a single dialogue line by removing action descriptions,
    stage directions, and other contextual information from the dialogue, leaving only the
    spoken lines.

    Args:
        client (OpenAI): An instance of the OpenAI client.
        dialogue (str): The dialogue line to clean.
        prompt (str): The system prompt to provide instructions for cleaning.

    Returns:
        str: The cleaned dialogue line, with actions/context removed.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": dialogue}
        ]
    )
    
    return response.choices[0].message.content.strip()


def main():
    print("Loading Rick and Morty dataset...")
    dataset = load_rick_and_morty_dataset()
    if hasattr(dataset, '__len__'):
        print(f"Loaded {len(dataset)} rows.")
    else:
        print("Loaded dataset, but the number of rows cannot be determined (IterableDataset).")
    

    print("Creating conversation pairs...")
    sharegpt_dataset = create_conversation_pairs(dataset)
    print(f"Created {len(sharegpt_dataset)} conversation pairs.")

    print("Cleaning conversations...")
    cleaned_dataset = clean_conversations(sharegpt_dataset)

    print("Pushing dataset to HuggingFace Hub...")
    cleaned_dataset.push_to_hub(
        "quantumsleeper/rick_and_morty_conversations_cleaned", 
        token=os.getenv("HUGGINGFACE_TOKEN")
    )
    print("Dataset pushed to HuggingFace Hub!")


if __name__ == "__main__":
    main()