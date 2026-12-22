# Private Patent Email Processing (Still in Progress)

A local-first pipeline that classifies patent-law correspondence and extracts structured fields into Excel, with privacy and high recall as primary goals.

![Patent email classification, BM25 retrieval, QLoRA extraction and Excel pipeline](patent-pipeline.png)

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

## Method

1. **Ingest and parse.** Read MSG/EML subject and plain-text body, preserve current-message/history boundaries, and parse relevant attachments. Native PDF text uses PyMuPDF; complex layouts and Word documents use Docling or native conversion, with OCR and selective vision where needed. Parsing failures remain visible for review.
2. **Classify.** V4 Ablation 1 identifies requested actions and assigns one or more categories. Classification remains separate from field extraction.
3. **Retrieve context.** Category/field-specific keyword queries rank parsed passages using BM25. The baseline allocates top-five candidates per field in rank rounds, deduplicates shared blocks and packs the retained evidence into the measured 8K input budget. Retrieval does not use reference answers.
4. **Extract fields.** Qwen receives one category's handbook, field definitions and retained evidence. The SFT V2 experiment produces values-only JSON with separate records for repeated matters. Missing or unresolved information stays null. Metadata-only categories 08, 09 and 11 bypass model-based field extraction.
5. **Validate, review and store.** Check types and available source support, preserve unresolved conflicts, and obtain human review before approval. Generate one Excel workbook per email with category worksheets using openpyxl; preserve versions and processing state locally.

**How SFT V2 was trained.** Provisional source-grounded silver labels were generated/reviewed with **GPT 6.3 Astra**, followed by correction imports and evidence checks. The corrected dataset contains **109 training and 35 validation email-category pairs**. Training starts from the original Qwen3.5-9B base using QLoRA for three epochs at learning rate 2e-5. Loss applies to the assistant target; prompt tokens and unresolved or retrieval-unsupported field values are masked with `-100`. Duplicate groups stay within their original folds. Class 05 is excluded from SFT V2; the original incomplete-retrieval email exclusions also remain. Silver labels are not independently human-verified gold.

## Evaluation

The client's priority is **high recall: false negatives are more costly than false positives**. Missing a requested task or required field creates more downstream risk than surfacing an extra candidate for human review. Precision is still tracked to keep that review workload manageable.

The frozen keyword-only BM25 comparison measures whether the retained prompt contains complete reviewed supporting evidence:

| Fold | Pooled complete-evidence coverage | Mean email-category task coverage |
|---|---:|---:|
| Training: 149 emails / 132 extraction tasks | **68.3%** (1,219 / 1,784 known facts) | **97.1%** |
| Reused validation: 62 emails / 46 extraction tasks | **93.2%** (428 / 459 known facts) | **96.9%** |

Partial evidence receives no complete-coverage credit; genuinely unstated, ambiguous and unassessable fields are excluded. Pooled coverage weights repeated records heavily, including the large IDS/Class 05 cases; mean task coverage weights tasks equally. These are **provisional context-availability scores, not generated-answer accuracy**, and the reused validation fold is development data rather than a pristine final test.

Classification evaluation uses **micro-F1, macro-F1 and per-class precision/recall**. Generated-field evaluation uses **per-field and per-class precision/recall/F1**, record recall and null behavior: **work in progress**, with value-normalization and record-structure auditing underway. Retrieval, classification and field-extraction scores are reported separately.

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
