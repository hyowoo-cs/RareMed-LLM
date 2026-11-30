"""Inference with the fine-tuned model."""

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def load_model(base="meta-llama/Llama-3.2-1B", adapter="./checkpoints/raremed-llm"):
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto")
    model = PeftModel.from_pretrained(model, adapter)
    tokenizer = AutoTokenizer.from_pretrained(base)
    return model, tokenizer

def predict(query: str, task: str = "diagnosis"):
    model, tokenizer = load_model()
    prompt = f"Task: {task}\nQuestion: {query}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7, top_p=0.9)
    return tokenizer.decode(outputs[0], skip_special_tokens=True).split("Answer:")[-1].strip()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--task", default="diagnosis")
    args = parser.parse_args()
    print(predict(args.query, args.task))
