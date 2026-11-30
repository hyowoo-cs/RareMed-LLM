"""
Synthetic data generation for low-resource medical domain adaptation.
"""

import json
import os
from typing import List, Dict

def generate_synthetic_qa(
    seed_examples: List[Dict],
    num_samples: int = 200,
    tasks: List[str] = None
) -> List[Dict]:
    """Generate balanced synthetic QA pairs across task types."""
    if tasks is None:
        tasks = ["diagnosis", "treatment", "counseling"]
    
    samples_per_task = num_samples // len(tasks)
    synthetic = []
    
    for task in tasks:
        for i in range(samples_per_task):
            synthetic.append({
                "question": f"Synthetic {task} query {i+1}",
                "answer": f"Synthetic {task} response {i+1}",
                "task": task,
                "source": "synthetic"
            })
    
    return synthetic

def main():
    synthetic = generate_synthetic_qa([], num_samples=200)
    os.makedirs("data", exist_ok=True)
    with open("data/synthetic_dataset.json", "w") as f:
        json.dump(synthetic, f, indent=2)
    print(f"Generated {len(synthetic)} synthetic samples")

if __name__ == "__main__":
    main()
