"""Shared training/inference MSG/EML extraction and minimal text preprocessing.

Run: python -m classification.parse_msg INPUT.msg --out-dir OUTPUT_DIRECTORY
"""

import argparse
from email import policy
from email.parser import BytesParser
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import unicodedata

import extract_msg


MISSING_TEXT = "this email msg file has no body or subject"
PREPROCESSOR_VERSION = "plain-text-v2"


@dataclass(frozen=True)
class EmailText:
    subject: str
    full_body: str


def extract_msg_text(path: str | Path) -> EmailText:
    """Return stored subject/plain body, without attachment or HTML/RTF access."""
    with extract_msg.Message(str(path), delayAttachments=True) as msg:
        subject = msg.subject
        # msg.body implicitly falls back to RTF; read PR_BODY directly instead.
        body = msg.getStringStream("__substg1.0_1000")
        if not subject or not subject.strip() or not body or not body.strip():
            # Explicit raise keeps validation active with python -O as well.
            raise AssertionError(MISSING_TEXT)
        return EmailText(subject=subject, full_body=body)


def normalize_text(text: str) -> str:
    """Normalize Unicode/whitespace while preserving paragraphs and all text."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_eml_text(path: str | Path) -> EmailText:
    """Read dictionary-style headers and the first eligible plain MIME body.

    Skip attachments, named inline files, nested emails, HTML, and RTF.
    """
    with Path(path).open("rb") as source:
        message = BytesParser(policy=policy.default).parse(source)
    subject = str(message["Subject"]) if message["Subject"] is not None else None

    def plain_body(part):
        if (part.get_content_disposition() == "attachment" or part.get_filename()
                or part.get_content_maintype() == "message"):
            return None
        if part.is_multipart():
            for child in part.iter_parts():
                body = plain_body(child)
                if body is not None:
                    return body
        elif part.get_content_type() == "text/plain":
            return part.get_content(errors="strict")
        return None

    body = plain_body(message)
    if not subject or not subject.strip() or not body or not body.strip():
        raise AssertionError(MISSING_TEXT)
    return EmailText(subject=subject, full_body=body)


def preprocess_text(email: EmailText) -> EmailText:
    """Shared text-only step; retains signatures and quoted history."""
    return EmailText(
        subject=" ".join(normalize_text(email.subject).split()),
        full_body=normalize_text(email.full_body),
    )


def parse_email(path: str | Path, *, mode: str = "inference") -> dict:
    """Shared parser; mode marks provenance and never changes classifier text."""
    if mode not in {"train", "inference"}:
        raise ValueError("mode must be train or inference")
    path = Path(path)
    if path.suffix.lower() == ".msg":
        email = preprocess_text(extract_msg_text(path))
    elif path.suffix.lower() == ".eml":
        email = preprocess_text(extract_eml_text(path))
    else:
        raise ValueError("Supported email formats are .msg and .eml")
    return {
        "preprocessor_version": PREPROCESSOR_VERSION,
        "mode": mode,
        "original_filename": path.name,
        **asdict(email),
        "latest_body": None,
        "quoted_history": None,
        "boundary_status": "unavailable",
    }


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("x", encoding="utf-8") as output:
        path.chmod(0o600)
        json.dump(record, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["train", "inference"], default="inference")
    args = parser.parse_args()
    output_path = args.out_dir / args.input.with_suffix(".json").name
    write_json(output_path, parse_email(args.input, mode=args.mode))
    print(f"Saved preprocessed email to {output_path}")


if __name__ == "__main__":
    main()
