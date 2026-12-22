import unittest
import json
from pathlib import Path
import tempfile
import unicodedata
from email.message import EmailMessage
from unittest.mock import patch

from classification.parse_msg import (
    EmailText, MISSING_TEXT, extract_msg_text, preprocess_text, main, parse_email,
)


class PlainMessage:
    def __init__(self, subject, body):
        self.subject = subject
        self.plain_body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def getStringStream(self, name):
        if name != "__substg1.0_1000":
            raise AssertionError("Only PR_BODY may be requested")
        return self.plain_body

    def __getattr__(self, name):
        raise AssertionError(f"Unexpected access to {name}")


class ExtractorTests(unittest.TestCase):
    def test_eml_plain_text_headers_attachments_and_nested_messages(self):
        message = EmailMessage()
        message["Subject"] = "신규 출원 / New filing"
        message.set_content("Do not file yet.\n\n확인을 기다려 주세요.")
        message.add_alternative("<p>Different HTML instructions</p>", subtype="html")
        message.add_attachment("Billing and accounting questions", subtype="plain", filename="category.txt")
        nested = EmailMessage()
        nested["Subject"] = "Legal questions"
        nested.set_content("Nested email must not become classifier text")
        message.add_attachment(nested)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "신규 출원.EML"
            path.write_bytes(message.as_bytes())
            record = parse_email(path, mode="train")
            self.assertEqual(record["subject"], "신규 출원 / New filing")
            self.assertEqual(record["full_body"], "Do not file yet.\n\n확인을 기다려 주세요.")
            self.assertEqual(record["original_filename"], path.name)
            self.assertEqual(record["mode"], "train")

    def test_eml_missing_subject_body_or_html_only_raises(self):
        for subject, body, subtype in [(None, "Body", "plain"), ("Subject", " ", "plain"),
                                       ("Subject", "<p>HTML only</p>", "html")]:
            with self.subTest(subject=subject, subtype=subtype), tempfile.TemporaryDirectory() as directory:
                message = EmailMessage()
                if subject is not None:
                    message["Subject"] = subject
                message.set_content(body, subtype=subtype)
                path = Path(directory) / "example.eml"
                path.write_bytes(message.as_bytes())
                with self.assertRaisesRegex(AssertionError, MISSING_TEXT):
                    parse_email(path)

    def test_msg_failure_is_not_reinterpreted_as_eml(self):
        with patch("classification.parse_msg.extract_msg_text", side_effect=AssertionError(MISSING_TEXT)), \
             patch("classification.parse_msg.extract_eml_text") as eml:
            with self.assertRaises(AssertionError):
                parse_email("empty.msg")
            eml.assert_not_called()

    def check_language_round_trip(self, subject, instruction, history):
        """Exercise extraction, normalization, Unicode filenames, and JSON I/O."""
        body = f"  {instruction}\r\n\r\n\r\n{history}\t "
        with patch("classification.parse_msg.extract_msg.Message",
                   return_value=PlainMessage(subject, body)):
            self.assertEqual(extract_msg_text("sample.msg"), EmailText(subject, body))
        with tempfile.TemporaryDirectory() as directory:
            name = f"{subject}.msg"
            with patch("sys.argv", ["parse_msg", str(Path("inputs") / name),
                                    "--out-dir", directory]), \
                 patch("classification.parse_msg.extract_msg.Message",
                       return_value=PlainMessage(subject, body)), \
                 patch("builtins.print"):
                main()
            output = Path(directory) / Path(name).with_suffix(".json")
            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(record["original_filename"], name)
            self.assertEqual(record["subject"], subject)
            self.assertEqual(record["full_body"], f"{instruction}\n\n{history}")

    def test_simplified_chinese_mandarin_round_trip(self):
        self.check_language_round_trip(
            "新专利申请", "请勿提交申请。申请号：202610123456.7；截止日期：2026-12-21。",
            "发件人：张女士\n之前的邮件：Please review claim 1。")

    def test_written_cantonese_round_trip(self):
        self.check_language_round_trip(
            "新專利申請", "唔好住提交申請，等我哋確認咗先。編號：HK123456；日期：2026-12-21。",
            "寄件人：陳小姐\n之前封電郵：Please review claim 1。")

    def test_korean_round_trip(self):
        self.check_language_round_trip(
            "신규 특허 출원", "아직 출원하지 마세요. 출원번호: 10-2026-0123456; 기한: 2026-12-21.",
            "보낸 사람: 김민수\n이전 이메일: Please review claim 1.")

    def test_decomposed_korean_normalizes_to_nfc(self):
        text = "신규 특허 출원"
        decomposed = unicodedata.normalize("NFD", text)
        self.assertEqual(preprocess_text(EmailText(decomposed, decomposed)),
                         EmailText(text, text))

    def test_plain_text_only_and_delayed_attachments(self):
        with patch("classification.parse_msg.extract_msg.Message",
                   return_value=PlainMessage("Subject", "Body")) as factory:
            self.assertEqual(extract_msg_text("sample.msg"), EmailText("Subject", "Body"))
            factory.assert_called_once_with("sample.msg", delayAttachments=True)

    def test_missing_fields_raise_exact_error_without_fallback(self):
        for subject, body in [(None, "Body"), ("", "Body"), (" \t", "Body"),
                              ("Subject", None), ("Subject", ""), ("Subject", "\r\n ")]:
            with self.subTest(subject=subject, body=body):
                with patch("classification.parse_msg.extract_msg.Message",
                           return_value=PlainMessage(subject, body)):
                    with self.assertRaises(AssertionError) as error:
                        extract_msg_text("sample.msg")
                    self.assertEqual(str(error.exception), MISSING_TEXT)

    def test_normalization_retains_instructions_and_history(self):
        email = EmailText(" RE:  Filing ", " Do not file.\r\n\r\nFrom: Earlier\r\n  File  now. ")
        self.assertEqual(preprocess_text(email), EmailText(
            "RE: Filing", "Do not file.\n\nFrom: Earlier\nFile now."))

    def test_json_uses_original_name_and_records_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            name = "New Application.2026 (Review) – filing.msg"
            with patch("sys.argv", ["parse_msg", str(Path("inputs") / name),
                                    "--out-dir", directory]), \
                 patch("classification.parse_msg.extract_msg.Message",
                       return_value=PlainMessage("Subject", "Body")), \
                 patch("builtins.print"):
                main()
                output = Path(directory) / Path(name).with_suffix(".json")
                record = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(record["original_filename"], name)
                self.assertEqual(record["subject"], "Subject")
                self.assertEqual(record["full_body"], "Body")
                # Re-running must not silently replace an existing result.
                with self.assertRaises(FileExistsError):
                    main()


if __name__ == "__main__":
    unittest.main()
