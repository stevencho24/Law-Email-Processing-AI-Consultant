# Private Patent Email Processing (Still in Progress)

A local-first pipeline that classifies patent-law correspondence and extracts structured fields into Excel, with privacy and high recall as primary goals.

![Patent email classification, BM25 retrieval, QLoRA extraction and Excel pipeline](patent-pipeline.png)

Patent-law correspondence mixes multilingual requests with attachments, so staff must piece together instructions and matter details across sources. This project aims to reduce manual triage and data entry through a privacy-focused local AI workflow that prioritizes catching required tasks and facts.

## Method

| Stage | Method | Output |
|---|---|---|
| Parse | [MSG/EML](classification/parse_msg.py#L84) plain text; [PyMuPDF/Docling](post_classification/extraction/pipeline.py#L201) for attachments, with OCR or selective vision as needed. Preserve history and source references. | Source-tagged text |
| Classify | [V4 Ablation 1](classification/method2%20QWEN/prototype_v4/classifier.py#L10) identifies requested actions and assigns multiple categories where appropriate. | Categories and actions |
| Retrieve | Keyword-only [BM25 scoring](post_classification/experiments/hybrid_retrieval/retrieval.py#L191-L196) with [field keyword queries](post_classification/experiments/bm25_field_keywords_v1_only_chunkextract/schemas.py#L133); [deduplicate and pack](post_classification/experiments/hybrid_regtrieval_8k_v2/compact.py#L168) the top five candidates per field within 8,192 input tokens. | Evidence packet |
| Extract | [SFT V2](QWEN%20SFT%20V2/train.py#L189) generates category-specific values-only JSON, with repeated records and nulls for missing information. | Field records |
| Review and store | [Validate](post_classification/extraction/pipeline.py#L360), obtain [human approval](post_classification/extraction/pipeline.py#L1222), and generate Excel through [openpyxl](post_classification/storage/archive.py#L159); track versions and review state in [SQLite](post_classification/storage/state.py#L15). | JSON, Excel and processing state |

Categories 08, 09 and 11 use metadata-only outputs and bypass model-based field extraction.

**SFT V2:** 109 training / 35 validation email-category pairs, using provisional silver labels generated/reviewed with **GPT 6.3 Astra**, correction imports and evidence checks. QLoRA starts from Qwen3.5-9B for three epochs at learning rate 2e-5; prompt tokens and unresolved or retrieval-unsupported values are loss-masked. Folds and duplicate groups stay fixed. Silver labels are not independently human-verified gold.

## Evaluation

**Recall is the priority: false negatives are more costly than false positives.** Precision tracks the human-review workload.

Keyword-only BM25 complete-evidence coverage for extraction categories **01, 02, 03, 04, 06, 07 and 10**:

| Fold | Number of Emails | Pooled evidence coverage | Mean task coverage |
|---|---:|---:|---:|
| Training | 98 | **98.7%** (667 / 676 facts) | **99.0%** |
| Validation | 32 | **97.5%** (195 / 200 facts) | **98.3%** |

Email counts are unique; multi-label emails can contribute several category tasks. Only complete supporting evidence receives credit. Unstated, ambiguous and unassessable facts are excluded. These are **provisional context-availability scores, not generated-answer accuracy**; validation was used during development and is not an untouched final test.

| Evaluation stage | Metrics / status |
|---|---|
| Classification | Micro-F1, macro-F1 and per-class precision/recall |
| Field extraction | Per-field and per-class precision/recall/F1, record recall and null behavior — **work in progress** |

## Other Ablations to Try

Planned experiments; model shortlist checked December 22, 2026. Compare total parameter counts with Qwen3.5-9B, rather than active parameters alone.

| Ablation | Planned comparison |
|---|---|
| Targeted data augmentation | Identify rare classes and the largest training-to-validation recall gaps. Add 1–2 source-checked English/Korean paraphrases per selected training email, preserving entities, dates, amounts and labels; compare per-class precision/recall/F1 at the same optimizer-step budget. |
| NVIDIA model | Test [Nemotron 3.5 Bolt E4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16): **8B total / 4B effective parameters**. Compare instruction following, field accuracy and English/Korean recall against Qwen3.5-9B. |
| Mistral model | Test [Ministral 3 8B Instruct 2512 BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16): **8.4B language + 0.4B vision parameters**. Start with the same text-only extraction task to isolate the model change. |
| Agent-guided RAG | Group candidates by section/table structure and explicit matter IDs where available, then run keyword-only BM25 within those groups. Allow one follow-up retrieval round for unresolved fields, with an 8,192-token input cap per call; compare evidence coverage, missed records and total latency against fixed top-five retrieval. |

Keep folds, source documents and field schemas fixed; augmented copies stay in their original training groups. For model swaps, preserve the selected evidence and report tokenizer-measured 8K overflows without truncation. Start with 4-bit inference; attempt QLoRA only after a 16GB VRAM smoke test. Report per-class precision/recall/F1, evidence coverage, hallucinated values, total tokens/model calls, latency and peak VRAM; the agent arm must count both rounds.

## Specifications

| Component | Current baseline / tested configuration |
|---|---|
| Workstation | Intel Core Ultra 9 285, NVIDIA GeForce RTX 5080 **16 GB VRAM**, 32 GB RAM, 1 TB SSD; GPU experiments use Linux under WSL2 |
| Open-weight model | **Qwen3.5-9B**; Ollama Q4_K_M for the existing inference workflow, Hugging Face weights with NF4 double quantization for QLoRA |
| Classification | **V4 Ablation 1**, joint multi-label classification across 11 patent-email categories; thinking disabled |
| Retrieval | **`bm25_field_keywords_v1_only_chunkextract`**, keyword-only BM25 with English/Korean field vocabularies and top-five candidates per field |
| Extraction budget | **8,192 input tokens**, measured with Qwen's tokenizer; selected source IDs and provenance are preserved |
| Fine-tuning | **SFT V2**, LoRA rank 16 / alpha 32, BF16 computation, gradient checkpointing, microbatch 1 and gradient accumulation 4 |
| Measured SFT memory | Full run peaked at **14,652 MiB (about 14.3 GiB) VRAM** without CPU offload; longest prepared input-plus-target sequence: 8,648 tokens |
| Output | Programmatically generated Excel workbooks, versioned JSON and SQLite processing/review state |

The diagram summarizes the selected research workflow. The SFT adapter has been trained and evaluated separately; integration of that adapter into the complete operational CLI remains in progress. Earlier dense-embedding and hybrid-retrieval experiments are comparison methods, not the selected baseline.

## Repository organization

To be documented after the remaining folder cleanup. See [the sanitized agent guide](forAgentREADME.md) for the current implementation boundaries.

## Setup

Python 3.12 is used for the GPU training environment. The existing document-processing stack has its own pinned dependencies:

```sh
python3 -m venv .venv-pipeline
.venv-pipeline/bin/python -m pip install -r post_classification/requirements-pipeline.txt

# Inspect the existing offline CLI; this does not start inference.
.venv-pipeline/bin/python -m post_classification.extraction.pipeline --help

# Run synthetic email-parser checks without client data or model calls.
.venv-pipeline/bin/python -m unittest discover -s classification/tests -p test_parse_msg.py
```

For local Ollama inference, install Ollama, fetch `qwen3.5:9b-q4_K_M`, and run the published tokenizer setup script before providing your own authorized inputs and workbook. The source workbook stays private because it contains personal template metadata; supply your own authorized field workbook using the CLI's `--workbook` option. Document/OCR model downloads are an explicit setup step, after which those components can operate locally.

SFT uses a **separate CUDA environment** with PyTorch, Transformers, PEFT and bitsandbytes; the document-processing requirements are not a training-environment lockfile. The tested training versions and CLI are documented in the agent guide. Training requires separately supplied model weights and prepared data; private benchmark/label-preparation drivers and trained adapters are not distributed here.

**Privacy:** Client emails, attachments, email-derived data and identifying artifacts are kept locally and excluded from version control through an explicit publication allowlist. Public documentation uses sanitized examples. The privacy goal is local inference; GPT-assisted silver-label preparation is a separate research step. Model weights, private backups, datasets, predictions and client-specific reports are also excluded.

The rules are listed in the root [`.gitignore`](.gitignore). They control which untracked files Git offers to include; they do not erase files or remove anything already committed.
