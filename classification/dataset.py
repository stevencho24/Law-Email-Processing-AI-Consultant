"""Recursive training extraction and text-only, batched data loading."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from classification.parse_msg import PREPROCESSOR_VERSION, parse_email, write_json


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_training_tree(source: Path, destination: Path) -> dict:
    """Mirror MSG/EML paths; keep failures/unsupported files in a private report."""
    source, destination = source.resolve(), destination.resolve()
    if not source.is_dir():
        raise ValueError("Training input must be a directory")
    if destination == source or source in destination.parents:
        raise ValueError("Extraction output must be outside the source tree")
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination.chmod(0o700)
    report = {"preprocessor_version": PREPROCESSOR_VERSION, "files": [], "labels": {}}
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        item = {"source_relative_path": relative.as_posix()}
        if path.is_symlink():
            item["status"] = "unsupported_symlink"
        elif path.suffix.lower() not in {".msg", ".eml"}:
            item["status"] = "unsupported_format"
        else:
            try:
                match = re.match(r"^(\d+)\s+", relative.parts[0])
                if len(relative.parts) < 2 or not match:
                    raise ValueError("Email must be under a numbered category folder")
                label = match.group(1).zfill(2)
                previous = report["labels"].setdefault(label, relative.parts[0])
                if previous != relative.parts[0]:
                    raise ValueError("Multiple category folders have the same numeric ID")
                sha = digest(path.read_bytes())
                output = destination / relative.with_suffix(".json")
                record = parse_email(path, mode="train")
                record.update(source_relative_path=relative.as_posix(), file_sha256=sha,
                              label_id=label, label_name=relative.parts[0])
                if output.exists():
                    if json.loads(output.read_text(encoding="utf-8")) != record:
                        raise ValueError("Existing output differs; use a fresh extraction directory")
                else:
                    write_json(output, record)
                item.update(status="ok", label_id=label,
                            extracted_relative_path=relative.with_suffix(".json").as_posix())
            except Exception as error:
                # Do not log arbitrary parser exception messages: they may contain email text.
                item.update(status="error", error_type=type(error).__name__)
                if isinstance(error, AssertionError):
                    item["error"] = "this email msg file has no body or subject"
        report["files"].append(item)
    report["counts"] = dict(Counter(item["status"] for item in report["files"]))
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    report_path = destination / "extraction_report.json"
    # This report is regenerated on each run, unlike the extracted originals.
    with report_path.open("w", encoding="utf-8") as output:
        report_path.chmod(0o600)
        json.dump(report, output, ensure_ascii=False, indent=2)
    return report


@dataclass(frozen=True)
class Sample:
    sample_id: str
    label_id: str
    subject: str
    full_body: str
    source_relative_path: str
    file_sha256: str

    @property
    def text(self) -> str:
        # Explicit allowlist: paths, filenames, labels, metadata never become features.
        return self.subject + "\n\n" + self.full_body


@dataclass(frozen=True)
class TrainingSample:
    """One email feature row, a union of labels, and every original source copy."""
    representative: Sample
    label_ids: tuple[str, ...]
    source_copies: tuple[Sample, ...]

    @property
    def sample_id(self):
        return digest(self.full_body.casefold().encode())

    @property
    def subject(self):
        return self.representative.subject

    @property
    def full_body(self):
        return self.representative.full_body

    @property
    def text(self):
        return self.representative.text


def load_samples(root: Path) -> list[Sample]:
    report = json.loads((root / "extraction_report.json").read_text(encoding="utf-8"))
    samples = []
    for entry in report["files"]:
        if entry["status"] != "ok":
            continue
        record = json.loads((root / entry["extracted_relative_path"]).read_text(encoding="utf-8"))
        samples.append(Sample(digest(record["source_relative_path"].encode()),
                              record["label_id"], record["subject"], record["full_body"],
                              record["source_relative_path"], record["file_sha256"]))
    return samples


def batches(samples: list[Sample], batch_size: int = 8):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(samples), batch_size):
        yield samples[start:start + batch_size]
