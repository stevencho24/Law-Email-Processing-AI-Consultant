"""Classify extracted emails sequentially; save private, resumable predictions and audit metrics."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score, hamming_loss, multilabel_confusion_matrix

from classify import (ClassificationError, METHOD_ROOT, ROOT, QwenClassifier, Result,
                      hash_text, load_email, write_private)


def inputs_from_report(root):
    report = json.loads((root / "extraction_report.json").read_text(encoding="utf-8"))
    entries = []
    for item in report["files"]:
        if item["status"] != "ok":
            continue
        relative = item["extracted_relative_path"]
        path = root / relative
        email = load_email(path)
        label = json.loads(path.read_text(encoding="utf-8"))["label_id"]
        entries.append({"relative_path": relative, "input_sha256": hash_text(email.subject + "\n\n" + email.full_body),
                        "body_sha256": hash_text(email.full_body.casefold()), "label_id": label})
    return entries, report


def load_records(path):
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            rows[record["relative_path"]] = record
    return rows


def summarize(entries, records, extraction_report):
    successful = [r for r in records.values() if r["status"] == "ok"]
    walls = [r["timing"]["wall_seconds"] for r in successful]
    summary = {"input_files": len(entries), "classified_files": len(successful),
               "error_files": sum(r["status"] == "error" for r in records.values()),
               "pending_files": len(entries) - len(records), "extraction_counts": extraction_report["counts"],
               "others_files": sum("11" in r["categories"] for r in successful),
               "wall_seconds_p50": statistics.median(walls) if walls else None,
               "wall_seconds_p95": float(np.percentile(walls, 95)) if walls else None,
               "total_successful_wall_seconds": sum(walls),
               "peak_reported_model_bytes": max([r.get("model_resident_bytes", 0) for r in successful], default=0),
               "memory_measurement": "maximum sampled Ollama model allocation, not peak process/system RSS"}
    # Deduplicate only evaluation scoring. Every source file was classified independently.
    groups = defaultdict(list)
    for entry in entries:
        groups[entry["body_sha256"]].append(entry)
    gold, predictions, canonical_rows = [], [], []
    for copies in groups.values():
        copies = sorted(copies, key=lambda e: e["relative_path"])
        canonical = copies[0]
        row = records.get(canonical["relative_path"])
        if not row or row["status"] != "ok":
            continue
        gold.append([int(f"{i:02d}" in {c["label_id"] for c in copies}) for i in range(1, 12)])
        predictions.append([int(f"{i:02d}" in row["categories"]) for i in range(1, 12)])
        canonical_rows.append({"relative_path": canonical["relative_path"],
                               "true_categories": sorted({c["label_id"] for c in copies}),
                               "predicted_categories": row["categories"], "source_copy_count": len(copies)})
    summary["unique_email_groups"] = len(groups)
    summary["unique_emails_scored"] = len(gold)
    summary["label_semantics"] = "folder-label unions; unlisted labels provisionally negative; incomplete annotations possible"
    summary["evaluation_scope"] = "descriptive existing-corpus benchmark, not an independent holdout"
    if gold:
        y, predicted = np.asarray(gold), np.asarray(predictions)
        summary.update(macro_f1=f1_score(y, predicted, average="macro", zero_division=0),
                       micro_f1=f1_score(y, predicted, average="micro", zero_division=0),
                       subset_accuracy=accuracy_score(y, predicted), hamming_loss=hamming_loss(y, predicted),
                       per_class=classification_report(y, predicted, target_names=[f"{i:02d}" for i in range(1, 12)],
                                                       output_dict=True, zero_division=0),
                       confusion_labels=[f"{i:02d}" for i in range(1, 12)],
                       multilabel_confusion_matrices=multilabel_confusion_matrix(y, predicted).tolist(),
                       confusion_matrix_order=[["TN", "FP"], ["FN", "TP"]])
    return summary, canonical_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "extracted_email_text")
    parser.add_argument("--run-dir", type=Path, default=METHOD_ROOT / "results/prototype-v1")
    parser.add_argument("--limit", type=int, help="Process at most this many pending files; resume without this flag")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    entries, extraction_report = inputs_from_report(args.input)
    classifier = QwenClassifier()
    config = classifier.preflight()
    config["inputs_sha256"] = hash_text(json.dumps(entries, sort_keys=True))
    config["python_packages"] = {}
    from importlib.metadata import version
    for name in ["ollama", "pydantic", "transformers", "scikit-learn"]:
        config["python_packages"][name] = version(name)
    manifest = args.run_dir / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["configuration"] != config:
            raise ValueError("Input/model/prompt/settings changed; use a new --run-dir")
    else:
        write_private(manifest, {"created_utc": datetime.now(timezone.utc).isoformat(), "configuration": config})
        for name, text in [("system_prompt_snapshot.md", classifier.system)]:
            path = args.run_dir / name
            path.write_text(text, encoding="utf-8")
            path.chmod(0o600)
    path = args.run_dir / "records.jsonl"
    records = load_records(path)
    completed_now = 0
    for index, entry in enumerate(entries):
        relative = entry["relative_path"]
        previous = records.get(relative)
        if previous and previous["status"] == "ok":
            saved = Result.model_validate_json((args.run_dir / "predictions" / relative).read_text())
            if saved.categories != previous["categories"]:
                raise ValueError("Saved prediction and audit record disagree")
            continue
        started = time.perf_counter()
        record = {"relative_path": relative, "input_sha256": entry["input_sha256"]}
        try:
            email = load_email(args.input / relative)
            current_hash = hash_text(email.subject + "\n\n" + email.full_body)
            if current_hash != entry["input_sha256"]:
                raise ClassificationError("input_changed_during_run")
            prediction = classifier.predict(email)
            categories = prediction.result.categories
            write_private(args.run_dir / "predictions" / relative, prediction.result.model_dump(), replace=True)
            record.update(status="ok", categories=categories, timing=prediction.timing)
            try:
                allocations = classifier.client.ps().models
                record["model_resident_bytes"] = max((m.size or 0 for m in allocations if m.model == config["model"]), default=0)
            except Exception:
                record["model_resident_bytes"] = 0
        except ClassificationError as error:
            record.update(status="error", error=error.code, wall_seconds=time.perf_counter() - started)
        records[relative] = record
        with path.open("a", encoding="utf-8") as output:
            path.chmod(0o600)
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        completed_now += 1
        summary, canonical = summarize(entries, records, extraction_report)
        write_private(args.run_dir / "evaluation.json", summary, replace=True)
        write_private(args.run_dir / "unique_email_predictions.json", {"records": canonical}, replace=True)
        print(f"[{index + 1}/{len(entries)}] {record['status']} "
              f"{round(time.perf_counter() - started, 1)}s; "
              f"Others={summary['others_files']}; errors={summary['error_files']}", flush=True)
        if args.limit and completed_now >= args.limit:
            break
    print(f"Run saved to {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
