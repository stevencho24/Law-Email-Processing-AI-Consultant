# Private Patent Email Processing (Still in Progress)

A local-first pipeline that classifies patent-law correspondence and extracts structured fields into Excel, with privacy and high recall as primary goals.

![Patent email classification, BM25 retrieval, QLoRA extraction and Excel pipeline](patent-pipeline.png)

## Method

| Stage | Method | Output |
|---|---|---|
| Parse | MSG/EML plain text; PyMuPDF/Docling for attachments, with OCR or selective vision as needed. Preserve history and source references. | Source-tagged text |
| Classify | V4 Ablation 1 identifies requested actions and assigns multiple categories where appropriate. | Categories and actions |
| Retrieve | Keyword-only BM25; top five candidates per field, deduplicated and packed within 8,192 input tokens. | Evidence packet |
| Extract | SFT V2 generates category-specific values-only JSON, with repeated records and nulls for missing information. | Field records |
| Review and store | Validate, obtain human approval, and generate Excel through openpyxl; track versions and review state in SQLite. | JSON, Excel and processing state |

Categories 08, 09 and 11 use metadata-only outputs and bypass model-based field extraction.

**SFT V2:** 109 training / 35 validation email-category pairs, using provisional silver labels generated/reviewed with **GPT 6.3 Astra**, correction imports and evidence checks. QLoRA starts from Qwen3.5-9B for three epochs at learning rate 2e-5; prompt tokens and unresolved or retrieval-unsupported values are loss-masked. Folds and duplicate groups stay fixed. Silver labels are not independently human-verified gold.

## Evaluation

**Recall is the priority: false negatives are more costly than false positives.** Precision tracks the human-review workload.

Keyword-only BM25 complete-evidence coverage for extraction categories **01, 02, 03, 04, 06, 07 and 10**:

| Fold | Tasks with known facts | Pooled evidence coverage | Mean task coverage |
|---|---:|---:|---:|
| Training | 115 | **98.7%** (667 / 676 facts) | **99.0%** |
| Reused validation | 35 | **97.5%** (195 / 200 facts) | **98.3%** |

Only complete supporting evidence receives credit. Unstated, ambiguous and unassessable facts are excluded. These are **provisional context-availability scores, not generated-answer accuracy**; the reused validation fold is development data rather than a pristine final test.

| Evaluation stage | Metrics / status |
|---|---|
| Classification | Micro-F1, macro-F1 and per-class precision/recall |
| Field extraction | Per-field and per-class precision/recall/F1, record recall and null behavior — **work in progress** |

Planned experiments: [Other Ablations to Try](#other-ablations-to-try).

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

## Other Ablations to Try

| Ablation | Planned comparison |
|---|---|
| Targeted data augmentation | Augment training examples for the least represented classes and those with the weakest generalization; keep evaluation folds fixed. |
| NVIDIA and Mistral models | Compare newer open-weight candidates under the same task, evaluation criteria and hardware constraints. |
| Agent-guided RAG | Test an agent using BM25 lexical retrieval and structure-based blocking to select evidence within the context budget. |
