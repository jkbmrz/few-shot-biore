# Few-Shot Biomedical Relation Extraction with Large Language Models

Code accompanying the paper **"Few-Shot Biomedical Relation Extraction with Large Language Models: A Viable Alternative to Supervised Learning?"**

This repository evaluates prompt-based biomedical relation extraction on the **BioREDirect** dataset using open-weight  large language models (LLMs).

## Pipeline

```text
BioREDirect (.pubtator)
        ↓
     parse.py
        ↓
   dataset.json
        ↓
    extract.py
        ↓
     results
        ↓
    evaluation
```

## Installation

```bash
pip install -r requirements.txt
```

## Data

Download the BioREDirect dataset from NCBI:

```bash
wget https://ftp.ncbi.nlm.nih.gov/pub/lu/BioREDirect/datasets.zip
unzip datasets.zip
```

## Models

The experiments in the paper use:
- `google/gemma-4-31B-it`
- `google/gemma-4-26B-A4B-it`
- `Qwen/Qwen3.5-27B`
- `Qwen/Qwen3.5-35B-A3B`

## Backends

Both remote API-based inference and local model execution is supported:
- `online` — OpenAI-compatible APIs
- `offline` — Local vLLM inference

## Tasks

Two extraction task paradigms are implemented:
- `classification` — predict the relation for a single entity pair.
- `generation` — extract multiple relations in a single model call.

## Quick Start

```bash
# Convert PubTator to JSON
python parse.py \
  --input bioredirect/bioredirect_bc8_test.pubtator \
  --output data/bc8_test.json

# Run offline extraction
python extract.py \
  --input-path data/bc8_test.json \
  --output-path results/ \
  --model <model> \
  --vllm-backend offline
  --task-type <task>

# Evaluate
python evaluate/performance.py \
  --gold data/bc8_test.json \
  --pred results/<run>.json \
  --eval_rt
```

## Citation

```bibtex
@inproceedings{mraz2026fewshotbiore,
  title={Few-Shot Biomedical Relation Extraction with Large Language Models: A Viable Alternative to Supervised Learning?},
  author={Mraz, Jakob and Curk, Tomaž and Zupan, Blaž},
  year={2026}
}
```
