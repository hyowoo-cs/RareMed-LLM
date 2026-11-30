"""Expert-in-the-loop dataset enrichment."""

import json
from typing import List, Dict

def enrich_with_feedback(outputs: List[Dict], validations: List[Dict]) -> List[Dict]:
    enriched = []
    for out, val in zip(outputs, validations):
        if val.get("approved"):
            enriched.append({
                "question": out["question"],
                "answer": val.get("corrected", out["answer"]),
                "task": out["task"],
                "source": "expert"
            })
    return enriched

def append_to_dataset(path: str, new_examples: List[Dict]):
    with open(path) as f:
        data = json.load(f)
    data.extend(new_examples)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Updated dataset: {len(data)} samples")
