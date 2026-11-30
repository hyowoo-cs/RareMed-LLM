"""Format synthetic data for supervised fine-tuning."""

import json
from datasets import Dataset

def format_dataset(input_path: str, output_path: str):
    with open(input_path) as f:
        data = json.load(f)
    
    formatted = [{
        "prompt": f"Task: {item['task']}\nQuestion: {item['question']}\nAnswer:",
        "completion": item["answer"]
    } for item in data]
    
    Dataset.from_list(formatted).save_to_disk(output_path)
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    format_dataset("data/synthetic_dataset.json", "data/formatted_dataset")
