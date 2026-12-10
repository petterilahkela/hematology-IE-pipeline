# Hematology Information Extraction Pipeline

## Project Context

This repository contains the implementation for a Master's thesis at Aalto University, conducted in collaboration with the Hematoscope Lab and HUS (Helsinki University Hospital). 

The project has two main objectives:
1. **Clinical Application:** To extract structured clinical variables from unstructured Finnish haematology bone marrow referrals and diagnostic reports, enabling downstream research on structured data.
2. **Methodological Evaluation:** To systematically compare progressive model adaptation strategies for Finnish clinical Information Extraction (IE). Specifically, it evaluates the performance gains from Finnish language pretraining (Poro 2 vs. LLaMA 3.1), task-specific fine-tuning (QLoRA), and Retrieval-Augmented Generation (RAG).


A two-stage LLM-based information extraction pipeline for Finnish haematology bone marrow referrals and reports. The pipeline extracts six structured clinical variables using prompt engineering, fine-tuning, and retrieval-augmented generation (RAG).

## Extracted Variables

| Variable | Source | Description |
|----------|--------|-------------|
| `suspected_dg` | Referral | Suspected diagnosis |
| `prev_cur_dg` | Referral | Previous confirmed diagnosis |
| `prev_cur_dg_status` | Referral | Status of prior condition |
| `treatment` | Referral | Most recent relevant treatment |
| `cur_dg` | Report | Current confirmed diagnosis |
| `cur_dg_status` | Report | Status of current diagnosis |

## Models

All models run locally via [Ollama](https://ollama.com) on the shared GPU server (loska) used for training and inference (NVIDIA RTX A4000, 16GB VRAM). The fine-tuned LLMs are registered in Ollama's internal registry and can be viewed using the ollama list command. The /mnt/data/petteril/models/ directory contains the base GGUF files and the FinBERT checkpoint. All LLMs are quantised to 4-bit GGUF (Q4_K_M) for local inference.

| Model | Model Identifier / Location |
|-------|-----------------------------|
| Llama 3.1 8B Instruct | `llama3.1:8b` (Ollama) |
| Poro2 8B Instruct | `Poro2-In:latest` (Ollama) |
| Poro2 FT | `poro2-finetuned-v3:latest` (Ollama) |
| Poro2 FT RAG | `poro2-finetuned-rag-v3:latest` (Ollama) |
| FinBERT | `TurkuNLP/bert-base-finnish-cased-v1` (fine-tuned, saved at `/mnt/data/petteril/models/bert-cur-dg-v1`) |

### Model Version Details

- **Llama 3.1 8B**: Ollama digest `46e0c10c039e` (accessed June 16, 2026); base model `meta-llama/Llama-3.1-8B-Instruct` commit `0e9e39f249a1`
- **Poro 2 8B Instruct**: `mradermacher/Llama-Poro-2-8B-Instruct-GGUF` commit `3b099f9` (accessed June 16, 2026); base model `LumiOpen/Llama-Poro-2-8B-Instruct` commit `dce56191` (accessed July 6, 2026)
- **Poro 2 FT**: Ollama digest `cbaa22e2eaa5`
- **Poro 2 FT RAG**: Ollama digest `ca7c90efabd0`
- **FinBERT base**: `TurkuNLP/bert-base-finnish-cased-v1` commit `57c8241f` (accessed October 15, 2026)
- **Ollama**: Version 0.24.0, temperature 0, context 4096 tokens, max output 768 tokens


## Code Structure

```
Code/
├── Prompt/          # LLM extraction scripts
├── FT/              # Fine-tuning scripts (QLoRA)
├── BERT/            # FinBERT benchmark scripts
├── Eval/            # Evaluation and analysis scripts
├── archive/         # Deprecated scripts from earlier iterations (not used in final pipeline)
Logs/                # Training logs
```

## Pipeline Overview
Note on unfinished code paths: The extraction scripts contain two paths that are not used in the final pipeline: an Anthropic API backend and a --benchmark mode. Both were started during early development and are kept only for transparency. The final pipeline uses the Ollama backend only.

Note on language: The pipeline uses Finnish-language prompts. An English translation is provided at Code/Prompt/EN_prompt_translation.md for readability only and was not used in training, inference, or evaluation.

### 1. LLM Extraction (Prompt/)
```bash
# Standard prompt
python extract_hematology_prompting_0308.py \
    --input data.xlsx --output results.xlsx \
    --model llama3.1:8b --batch-size 1 --concurrency 1

# RAG version
python extract_hematology_prompting_rag_v3.py \
    --input data.xlsx --output results.xlsx \
    --model poro2-finetuned-rag-v3:latest --batch-size 1 --concurrency 1
```

### 2. Fine-tuning (FT/)
```bash
python prepare_finetune_data_v3.py
python prepare_finetune_data_rag_v3.py
python finetune_v3.py
python finetune_rag_v3.py  # Fine-tuning for the RAG pipeline
python merge_and_convert.py  # convert to GGUF and quantise
```

### 3. FinBERT Benchmark (BERT/)
```bash
python prepare_bert_data.py --train train_v3.xlsx --val val_v3.xlsx --test test_v3.xlsx --output bert_data/
python finetune_bert.py
python predict_bert.py --model bert-cur-dg-v1 --test bert_test.csv --gold test_v3.xlsx --output bert_predictions.xlsx
python evaluate_bert.py --input bert_predictions.xlsx --output bert_analysis/
```

### 4. Evaluation (Eval/)
**Evaluation & Label Mapping Note:**
Diagnostic categories in clinical text can overlap depending on available referral and pathology context. During manual evaluation, a **lenient review** approach was used: predictions do not require an exact string match as long as they are clinically accurate and useful in context. Further label standardization remains an area for future refinement.
```bash
python prepare_for_evaluation_v3.py --test test_v3.xlsx --llama results_llama.xlsx ...
python analyse_cur_dg_v5.py --input eval.xlsx --mapping label_mapping_extended_eval.json --output cur_dg_analysis/
python analyse_other_fields_v4.py --input eval.xlsx --output other_fields_analysis/
```

## Data

Patient data is not included in this repository due to privacy constraints. The train/val/test split (2,377 / 316 / 357 samples) was obtained by matching record IDs with a collaborator’s parallel project rather than using an independent splitting script. `archive/FT/split_data_v3_NotUsed.py` contains an alternative splitting approach that does not reproduce the exact split used.

FinBERT's 43 current diagnosis classification labels are derived from the annotated gold values in the training set (*n* = 2,377), rather than from the JSON mapping files, which were developed iteratively as **helper dictionaries** for post-hoc normalisation and automated evaluation analysis. They do not define or restrict the model's training label space, and their metadata lists (`canonical_categories_cur_dg`) include reference categories that do not appear in the training split. See [`Code/FT/cur_dg_categories.md`](Code/FT/cur_dg_categories.md) for the full list and training counts.

## Requirements

- Python 3.8+
- Ollama
- transformers, torch, datasets, scikit-learn, pandas, openpyxl, matplotlib
