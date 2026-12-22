import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify import ClassificationError, EmailText, QwenClassifier, Result, load_email
from pydantic import ValidationError
from evaluate import summarize


class Budget:
    version = {"revision": "synthetic-tokenizer"}
    def count(self, messages):
        return 100


class FakeClient:
    def __init__(self, content='{"categories":["01","03"]}', reason="stop", actual=100):
        self.content, self.reason, self.actual = content, reason, actual
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(done=True, done_reason=self.reason, message=SimpleNamespace(content=self.content),
                               prompt_eval_count=self.actual)


class ClassifierTests(unittest.TestCase):
    def test_preflight_records_local_model_digest_and_server_version(self):
        client = FakeClient()
        client.list = lambda: SimpleNamespace(models=[SimpleNamespace(model="qwen3.5:9b-q4_K_M", digest="sha256:synthetic")])
        client.show = lambda model: SimpleNamespace(template="synthetic template")
        classifier = QwenClassifier(client=client, budget=Budget())
        with patch("classify.runtime_version", return_value="synthetic-version"):
            config = classifier.preflight()
        self.assertEqual(config["model_digest"], "sha256:synthetic")
        self.assertEqual(config["ollama_version"], "synthetic-version")
        self.assertFalse(client.calls)

    def test_missing_model_is_not_classified_as_others(self):
        client = FakeClient()
        client.list = lambda: SimpleNamespace(models=[])
        classifier = QwenClassifier(client=client, budget=Budget())
        with self.assertRaises(ClassificationError) as error:
            classifier.preflight()
        self.assertEqual(error.exception.code, "model_not_installed")

    def test_schema_accepts_multilabel_and_others_and_rejects_invalid_values(self):
        self.assertEqual(Result(categories=["03", "01"]).categories, ["01", "03"])
        self.assertEqual(Result(categories=["11"]).categories, ["11"])
        for invalid in [{"categories": []}, {"categories": ["99"]}, {"categories": ["01", "01"]},
                        {"categories": [1]}, {"categories": "01"}, {"categories": ["01"], "confidence": .9}, {}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                Result.model_validate(invalid)

    def test_only_subject_body_sent_with_schema_and_settings(self):
        client = FakeClient()
        classifier = QwenClassifier(client=client, budget=Budget())
        result = classifier.predict(EmailText("신규 출원", "Please prepare a new application.")).result
        self.assertEqual(result.categories, ["01", "03"])
        call = client.calls[0]
        payload = json.loads(call["messages"][1]["content"])
        self.assertEqual(payload, {"subject": "신규 출원", "body": "Please prepare a new application."})
        self.assertEqual(call["format"], Result.model_json_schema())
        self.assertFalse(call["think"])
        self.assertFalse(call["stream"])
        self.assertEqual(call["options"]["temperature"], 0)
        self.assertEqual(call["options"]["num_ctx"], 16384)
        self.assertIn('only "11"', call["messages"][0]["content"])

    def test_uncertain_model_result_is_others_but_failures_are_not(self):
        classifier = QwenClassifier(client=FakeClient('{"categories":["11"]}'), budget=Budget())
        self.assertEqual(classifier.predict(EmailText("Unclear", "Please handle this.")).result.categories, ["11"])
        for content, reason, expected in [("not JSON", "stop", "invalid_model_output"),
                                          ('{"categories":[]}', "stop", "invalid_model_output"),
                                          ('{"categories":["01"]}', "length", "incomplete_or_truncated_response")]:
            classifier = QwenClassifier(client=FakeClient(content, reason), budget=Budget())
            with self.subTest(content=content), self.assertRaises(ClassificationError) as error:
                classifier.predict(EmailText("Subject", "Body"))
            self.assertEqual(error.exception.code, expected)

    def test_oversized_input_is_rejected_before_call_without_truncation(self):
        class LargeBudget(Budget):
            def count(self, messages):
                return 16000
        client = FakeClient()
        classifier = QwenClassifier(client=client, budget=LargeBudget())
        with self.assertRaises(ClassificationError) as error:
            classifier.predict(EmailText("Subject", "Long body"))
        self.assertEqual(error.exception.code, "context_budget_exceeded")
        self.assertFalse(client.calls)

    def test_transport_errors_not_turned_into_others(self):
        class Broken(FakeClient):
            def chat(self, **kwargs):
                raise TimeoutError("synthetic timeout")
        classifier = QwenClassifier(client=Broken(), budget=Budget())
        with self.assertRaises(ClassificationError) as error:
            classifier.predict(EmailText("Subject", "Body"))
        self.assertEqual(error.exception.code, "inference_transport_error")

    def test_json_loader_discards_label_and_attachment_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private.json"
            path.write_text(json.dumps({"subject": "Subject", "full_body": "Body", "label_id": "10",
                                        "original_filename": "invoice.msg", "attachments": ["invoice.pdf"]}))
            email = load_email(path)
            self.assertEqual(email, EmailText("Subject", "Body"))
            path.write_text('{"subject":"Subject","full_body":" "}')
            with self.assertRaises(AssertionError):
                load_email(path)

    def test_scoring_unions_duplicate_gold_labels_but_uses_one_canonical_prediction(self):
        entries = [{"relative_path": "a.json", "body_sha256": "same", "label_id": "01"},
                   {"relative_path": "b.json", "body_sha256": "same", "label_id": "03"}]
        rows = {p: {"status": "ok", "categories": ["01", "03"], "timing": {"wall_seconds": 1.}}
                for p in ["a.json", "b.json"]}
        summary, scored = summarize(entries, rows, {"counts": {"ok": 2}})
        self.assertEqual(summary["classified_files"], 2)
        self.assertEqual(summary["unique_emails_scored"], 1)
        self.assertEqual(summary["subset_accuracy"], 1.)
        self.assertEqual(scored[0]["true_categories"], ["01", "03"])


if __name__ == "__main__":
    unittest.main()
