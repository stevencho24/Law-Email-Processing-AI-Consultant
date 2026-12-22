"""Local subject/body-only Qwen classification, schema validation, and single-email CLI."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from typing import Literal

METHOD_ROOT = Path(__file__).resolve().parent
ROOT = METHOD_ROOT.parent
sys.path.insert(0, str(ROOT))

from ollama import Client
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from classification.parse_msg import EmailText, MISSING_TEXT, PREPROCESSOR_VERSION, parse_email, preprocess_text

Category = Literal["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11"]
MODEL = "qwen3.5:9b-q4_K_M"
OPTIONS = {"temperature": 0, "num_ctx": 16384, "num_predict": 2048}


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    categories: list[Category] = Field(min_length=1, max_length=11)

    @field_validator("categories")
    @classmethod
    def unique_categories(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("Duplicate category IDs")
        return sorted(values)


class ClassificationError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def hash_text(text):
    return sha256(text.encode("utf-8")).hexdigest()


def runtime_version():
    with httpx.Client(trust_env=False, timeout=10.) as client:
        response = client.get("http://127.0.0.1:11434/api/version")
        response.raise_for_status()
        return response.json()["version"]


def write_private(path: Path, data: dict, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        temporary.chmod(0o600)
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def load_email(path: Path) -> EmailText:
    if path.suffix.lower() == ".json":
        record = json.loads(path.read_text(encoding="utf-8"))
        subject, body = record.get("subject"), record.get("full_body")
    else:
        record = parse_email(path, mode="inference")
        subject, body = record["subject"], record["full_body"]
    if not isinstance(subject, str) or not isinstance(body, str) or not subject.strip() or not body.strip():
        raise AssertionError(MISSING_TEXT)
    return preprocess_text(EmailText(subject, body))


class TokenBudget:
    def __init__(self, path=METHOD_ROOT / "models/tokenizer"):
        from transformers import AutoTokenizer
        self.version = json.loads((path / "tokenizer_version.json").read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)

    def count(self, messages):
        return len(self.tokenizer.apply_chat_template(messages, tokenize=True,
                   add_generation_prompt=True, enable_thinking=False))


@dataclass
class Prediction:
    result: Result
    timing: dict


class QwenClassifier:
    def __init__(self, *, client=None, budget=None):
        self.client = client or Client(host="http://127.0.0.1:11434", timeout=600., trust_env=False)
        self.budget = budget or TokenBudget()
        prompt = (METHOD_ROOT / "prompts/classify_system.md").read_text(encoding="utf-8")
        context = (ROOT / "knowledge/qwen_classification_context.md").read_text(encoding="utf-8")
        self.schema = Result.model_json_schema()
        self.system = prompt + "\n\n" + context + "\n\nOutput schema:\n" + json.dumps(self.schema, sort_keys=True)
        self.config = {"model": MODEL, "prompt_sha256": hash_text(prompt), "context_sha256": hash_text(context),
                       "schema_sha256": hash_text(json.dumps(self.schema, sort_keys=True)),
                       "tokenizer": self.budget.version, "options": OPTIONS, "think": False,
                       "keep_alive": "10m", "preprocessor_version": PREPROCESSOR_VERSION,
                       "uncertainty_policy": "model_outputs_11_when_unsure", "concurrency": 1}

    def preflight(self):
        models = self.client.list().models
        match = next((m for m in models if m.model == MODEL), None)
        if match is None:
            raise ClassificationError("model_not_installed")
        shown = self.client.show(MODEL)
        self.config.update(model_digest=match.digest, ollama_version=runtime_version(),
                           template_sha256=hash_text(shown.template or ""))
        return self.config

    def messages(self, email: EmailText):
        # Explicit allowlist: never serialize the extracted record or its path/label metadata.
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": json.dumps({"subject": email.subject, "body": email.full_body}, ensure_ascii=False)}]

    def predict(self, email: EmailText) -> Prediction:
        if not email.subject.strip() or not email.full_body.strip():
            raise AssertionError(MISSING_TEXT)
        messages = self.messages(preprocess_text(email))
        expected = self.budget.count(messages)
        # Reserve output and template/runtime differences; never slice an email to fit.
        if expected + OPTIONS["num_predict"] + 256 > OPTIONS["num_ctx"]:
            raise ClassificationError("context_budget_exceeded")
        start = time.perf_counter()
        try:
            response = self.client.chat(model=MODEL, messages=messages, format=self.schema, think=False,
                                        options=dict(OPTIONS), keep_alive="10m", stream=False)
        except Exception as error:
            raise ClassificationError("inference_transport_error") from error
        elapsed = time.perf_counter() - start
        if not response.done or response.done_reason != "stop":
            raise ClassificationError("incomplete_or_truncated_response")
        try:
            result = Result.model_validate_json(response.message.content)
        except ValidationError as error:
            raise ClassificationError("invalid_model_output") from error
        actual = response.prompt_eval_count
        if actual is not None and (actual + OPTIONS["num_predict"] > OPTIONS["num_ctx"] or actual < expected - 256):
            raise ClassificationError("possible_input_truncation")
        timing = {"wall_seconds": elapsed, "estimated_prompt_tokens": expected}
        for field in ["load_duration", "prompt_eval_count", "prompt_eval_cached_count", "prompt_eval_duration",
                      "eval_count", "eval_duration", "total_duration"]:
            timing[field] = getattr(response, field, None)
        return Prediction(result, timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    classifier = QwenClassifier()
    classifier.preflight()
    prediction = classifier.predict(load_email(args.input))
    write_private(args.out, prediction.result.model_dump())
    write_private(args.out.with_suffix(".metadata.json"), {"configuration": classifier.config, "timing": prediction.timing})
    print(f"Prediction saved to {args.out}")


if __name__ == "__main__":
    main()
