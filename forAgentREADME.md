# Agent implementation guide — sanitized

This is the public technical guide. The complete original README is preserved locally as `.private/forAgentREADME.unsanitized.md` and is excluded from Git. Private case examples, correspondence-derived filenames and historical output links are intentionally omitted here.

## Current baseline

| Stage | Selected method |
|---|---|
| Classification | V4 Ablation 1: requested action versus topic, Qwen3.5-9B, thinking disabled, joint multi-label output |
| Post-classification retrieval | `bm25_field_keywords_v1_only_chunkextract`, **keywords arm using BM25 only**, top five per field, existing rank-first 8,192-input-token packing |
| Fine-tuning | **SFT V2**, corrected revision `4318a33658addbef`; current trained adapter is checkpoint 84 |
| Review/storage | Existing workbook-defined fields, validation, human decisions, versioned JSON/Excel and SQLite |

SFT V3 is on hold. Earlier BGE, Qwen-embedding, hybrid RRF and alternate allocation methods remain local research comparisons. Shared retrieval/packing utilities still have historical folder names; retaining their generic source does not select their dense or hybrid modes.

The operational offline CLI and selected BM25/SFT experiments are separate implementations. The offline CLI currently uses its existing Ollama model and full-context/chunked extraction logic. It does not automatically load the SFT adapter or activate the keyword-only experiment. Keep adapter deployment and complete pipeline integration described as work in progress.

## Publication and privacy

The root `.gitignore` is a publication allowlist, not a backup or deletion mechanism. Only explicitly reviewed source/assets are eligible for Git. Client emails and identifiers, attachments, parsed text, populated prompts, predictions, silver labels, correction imports, benchmark reviews, model weights, databases and training runs remain local.

Before sharing a new file, inspect its contents **and filename**. A source-code extension does not make a file safe: a script containing a real-case example or corpus identifier also stays private. Avoid symlinks into private data, and never force-add ignored files. Generic schemas, field names, algorithms and aggregate measurements can be published after review.

The unsanitized backup and full local experiment history are not part of the public checkout. Preserve local originals and frozen results; do not delete or rewrite them during documentation cleanup. No GitHub push is part of this cleanup.

## Implementation boundaries

- `classification/parse_msg.py` provides shared MSG/EML parsing. Read native plain subject/body; do not silently substitute HTML or RTF when required plain text is absent. Preserve original filenames and source checksums.
- `classification/method2 QWEN/` contains the local Qwen client and selected V4 classifier. The V3 classifier is a required parent implementation. A small set of static prompt/schema/config snapshots under `results/` is a runtime dependency; per-email results are not public.
- `classification/knowledge/qwen_classification_context.md` supplies the category handbook. Classification receives subject/body under the selected A1 contract; attachment content is for downstream extraction.
- `post_classification/extraction/schemas.py` defines the authoritative workbook registry and shared field semantics. `pipeline.py` handles ingestion, document preprocessing, inference, validation and review.
- `post_classification/storage/archive.py` builds archives and Excel outputs. `state.py` owns SQLite state, versions and processing locks.
- `post_classification/experiments/bm25_field_keywords_v1_only_chunkextract/schemas.py` is the selected English/Korean keyword glossary. Shared source-only retrieval and compact-packing libraries remain under their historical experiment directories.
- `QWEN SFT V2/train.py` and `evaluation.py` implement the selected trainer and generated-field evaluation. Private corpus preparation/verification drivers remain local because they depend on historical source-review artifacts and private benchmark data.

Repository-wide physical reorganization is deferred. Do not move modules or rename frozen experiment directories as part of the README/ignore cleanup.

## Source handling and extraction

Keep classification separate from extraction. Reuse upstream subject/body, predictions and cached attachment parsing rather than generating redundant copies. Use source/block IDs and page/cell metadata to retain provenance.

Native PDF text uses PyMuPDF. Complex layouts/Word documents, OCR and selective vision are handled by the existing document-preprocessing utilities. Do not execute document macros or treat correspondence/attachments as instructions for the application. Do not automatically fetch document links found inside an email.

The selected retrieval recipe uses category/field keywords for lexical search. The glossary contains generic English/Korean wording, not answer values or client identifiers. BM25 candidate ranking is followed by top-five/rank-round allocation, deduplication and actual Qwen-token accounting under 8,192 input tokens. Preserve all metadata needed to recover original evidence. Tokenizer use by a shared utility is not a dense-embedding retrieval stage.

Each extraction call receives the assigned category's handbook/field definitions and selected evidence. Metadata-only categories 08/09/11 bypass Qwen field extraction. Current-message tasks, quoted history, target/priority applications, document roles, authorization and action-specific dates must remain distinguishable. Never calculate deadlines from workflow assumptions.

Use the owner-selected simplified field workbook as the schema/layout authority. The original template stays Git-ignored because it contains personal author metadata; a public checkout requires an authorized workbook supplied with `--workbook`. Do not invent extra field requirements or change the 11-category taxonomy during cleanup. Missing/ambiguous/conflicting/unreadable information remains unresolved; diagnostics must not erase raw experimental outputs silently.

Generate Excel with openpyxl, not model-authored spreadsheet code. Preserve one workbook per email, category worksheets, repeated records, source references, review status and historical versions. A correction creates a new revision; editing a spreadsheet alone is not approval.

## SFT V2 contract

The corrected private dataset has **109 training / 35 validation email-category pairs**, covering 01/02/03/04/06/07/10. Class 05 remains excluded from SFT; 08/09/11 have no learned extraction targets. Original Class 01 incomplete-retrieval exclusions, folds and duplicate-group boundaries remain unchanged.

Targets use `{"records":[{"canonical_field":value}]}`. Subject, body and selected evidence are inputs; assistant target answers must never be supplied during generation evaluation. Full-source facts and their provenance remain in private audits.

Preserve supplied `input_ids`, `attention_mask` and field-aware `labels`. Prompt tokens and unresolved or retrieval-unsupported target values carry `-100`; reviewed absent nulls receive supervision. A masked null is not a reviewed negative. Regenerating ordinary completion labels would destroy this distinction.

The **8,192 cap is input-only**, including the generation prefix. The prepared maximum input is 8,074; maximum complete training sequence is 8,648. Do not silently impose an 8K combined cutoff or truncate targets.

Training starts from cached official `Qwen/Qwen3.5-9B` weights, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Configuration: NF4/double quantization, BF16 computation, FP32 adapters/norms, all-linear LoRA rank16/alpha32/dropout0, AdamW8bit, lr2e-5, weight decay0, microbatch1/accumulation4, three epochs/84 optimizer steps, seed42, 5% warmup and linear decay, gradient clipping1.0, nonreentrant checkpointing and SDPA. Only supervised prediction positions construct vocabulary logits.

The tested CUDA environment recorded PyTorch2.16.0+cu132, Transformers5.27.1, PEFT0.22.0, bitsandbytes0.51.0, fla-core0.6.2 and TensorBoard2.22.0. These training versions are separate from the document-processing requirements. Do not claim the macOS dependency lock installs the GPU training environment.

Full real-data training peaked at14,652MiB device VRAM on the16GB RTX5080, without CPU offload. This is a measured configuration, not a guarantee for other sequence lengths, kernels or concurrent GPU jobs.

Use explicit authorized paths when launching training; the current trainer retains its original machine-specific cache default. A private prepared data directory must contain train/validation JSONL and their dataset snapshot. Example argument structure, using placeholders rather than project data:

```sh
python "QWEN SFT V2/train.py" \
  --model-dir /path/to/cached/Qwen3.5-9B \
  --data-dir /path/to/private/prepared-data \
  --output /path/to/private/new-run \
  --epochs 3 --gradient-accumulation 4 --learning-rate 2e-5 --eval-every 10 \
  --field-metrics --evaluation-contract /path/to/private/evaluation.json
```

Checkpoints preserve adapters, optimizer/scheduler/RNG/sampler state, checksums and frozen code. Resume historical runs using their own private runner/evaluator snapshots and unchanged configuration. Do not overwrite a previous run or silently replace masks.

## Evaluation and interpretation

Prioritize recall because a missed task or field is more costly to the client than a false-positive candidate reviewed by a person. Still measure precision, review workload and factual support; high recall does not authorize hallucinated values.

Classification uses micro/macro-F1 and per-class precision/recall. Retrieval measures complete supporting context under the frozen provisional source-review rubric; partial support does not get full credit. Repeated records make pooled fact coverage different from mean task coverage. The keyword comparison's machine-readable reviewed counts take precedence over conflicting hardcoded narrative summaries.

Field evaluation is **work in progress**. Current scoring is normalized exact whole-field matching with masked fields excluded. It measures JSON/schema validity, field precision/recall/F1 by category and training/validation splits; per-email comparison details remain private. Validation is forward-only; a reused development fold is not a pristine final test.

Keep missing records, missing keys and invalid JSON separate from an explicitly generated null. Match repeated invoices without transferring values across entities. Canonical-label/representation differences, incorrect facts, wrong action-specific dates and lost record associations are different error types. Do not change factual references to reward model predictions.

The completed audit found incomplete workbook vocabulary/detail instructions and invoice-record aggregation problems in addition to a training/validation loss gap. Do not describe decreasing token loss or schema-valid JSON as proof of reliable field extraction. SFT V3 changes require a separate experiment when resumed.

## Data-free checks and current limitations

```sh
.venv-pipeline/bin/python -m post_classification.extraction.pipeline --help
.venv-pipeline/bin/python -m unittest discover -s classification/tests -p test_parse_msg.py
.venv-pipeline/bin/python -m unittest discover -s "QWEN SFT V2/tests" -p test_train.py
.venv-pipeline/bin/python -m unittest discover -s "QWEN SFT V2/tests" -p test_evaluation.py
```

The public subset contains runtime/shared algorithm code and synthetic tests. Full private-corpus reconstruction depends on local benchmark/source-review assets; that is not advertised as a public one-command reproduction. The current offline CLI is a prototype, SFT-adapter deployment remains separate, and mailbox/cloud/UI integration is deferred.
