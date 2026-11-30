# RareMed-LLM (2026 version)

[![CI](https://github.com/hyowoo-cs/RareMed-LLM/actions/workflows/ci.yml/badge.svg)](https://github.com/hyowoo-cs/RareMed-LLM/actions/workflows/ci.yml)

A pipeline for adapting small open-source LLMs (Llama) to a low-resource medical domain, **hyperhidrosis** (excessive sweating), using LoRA fine-tuning and expert-in-the-loop review.

> 2026 rebuild of my 2024–2026 assistive-AI project. The original code was lost when my previous laptop was reformatted, so this version re-implements the pipeline. This repository is currently a pipeline scaffold: the data generator writes placeholder question–answer pairs, and no model has been trained or benchmarked yet.

## Pipeline

1. **Data:** expand a small seed set of question–answer pairs into a larger training set (`data/generate_synthetic.py`) and format it for instruction tuning (`data/prepare_dataset.py`)
2. **LoRA fine-tuning:** parameter-efficient fine-tuning of a small Llama model with Hugging Face PEFT (`training/finetune.py`, `training/config.yaml`)
3. **Inference:** load the adapted model and answer questions (`inference/predict.py`)
4. **Expert in the loop:** fold expert feedback on model answers back into the dataset (`inference/expert_loop.py`)
5. **Evaluation:** compute answer-quality metrics (`evaluation/evaluate.py`)

## Status and next steps

- Replace placeholder data with a curated, expert-reviewed hyperhidrosis Q&A set
- Run LoRA fine-tuning on a GPU and report evaluation results
- Add tests for data formatting and metric computation

## Run

```bash
pip install -r requirements.txt
python data/generate_synthetic.py
python data/prepare_dataset.py
python training/finetune.py --model meta-llama/Llama-3.2-1B
python inference/predict.py --query "What treatments exist for focal hyperhidrosis?"
```

Fine-tuning requires a GPU and access to the Llama weights on Hugging Face.

## Disclaimer

Research and educational project only. It is not medical advice and not a medical device.
