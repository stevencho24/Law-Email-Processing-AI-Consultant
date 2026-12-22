"""Value scoring, masked fields, record alignment and structural validity."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('qwen_sft_metrics', Path(__file__).resolve().parents[1] / 'evaluation.py')
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


class MetricTests(unittest.TestCase):
    def test_wrong_positive_counts_fp_and_fn_and_masked_fields_are_ignored(self):
        gold = {'records': [{'name': 'Alice', 'date': '2026-01-01', 'absent': None, 'masked': None}]}
        prediction = {'records': [{'name': 'Bob', 'date': '2026-01-01', 'absent': 'invented', 'masked': 'unresolved'}]}
        counts, _ = metrics.score_example(gold, prediction, [['name', 'date', 'absent']])
        self.assertEqual((counts['tp'], counts['fp'], counts['fn'], counts['masked_fields']), (1, 2, 1, 1))
        self.assertAlmostEqual(metrics.rates(counts)['precision'], 1/3)
        self.assertAlmostEqual(metrics.rates(counts)['recall'], 1/2)

    def test_record_order_is_irrelevant_but_extra_record_is_penalized(self):
        gold = {'records': [{'name': 'Alice'}, {'name': 'Bob'}]}
        prediction = {'records': [{'name': 'BOB'}, {'name': ' Alice '}, {'name': 'Extra'}]}
        counts, _ = metrics.score_example(gold, prediction, [['name'], ['name']])
        self.assertEqual((counts['tp'], counts['fp'], counts['fn']), (2, 1, 0))

    def test_schema_rejects_missing_unknown_wrong_type_and_invalid_calendar_date(self):
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['when'],
            'properties': {'when': {'anyOf': [{'type': 'string', 'pattern': r'^\d{4}-\d{2}-\d{2}$'}, {'type': 'null'}]}}}
        for prediction in ({}, {'when': True}, {'when': '2026-02-30'}, {'when': None, 'extra': None}):
            self.assertFalse(metrics.valid_schema(prediction, schema))
        self.assertTrue(metrics.valid_schema({'when': '2026-02-28'}, schema))

    def test_partial_arrays_are_wrong_and_order_whitespace_case_are_normalized(self):
        gold = {'records': [{'names': ['Alice', 'Bob'], 'authorization': False}]}
        counts, _ = metrics.score_example(gold, {'records': [{'names': ['BOB', ' Alice '], 'authorization': 0}]}, [['names', 'authorization']])
        self.assertEqual((counts['tp'], counts['fp'], counts['fn']), (1, 1, 1))
        counts, _ = metrics.score_example(gold, {'records': [{'names': ['Alice'], 'authorization': False}]}, [['names', 'authorization']])
        self.assertEqual((counts['tp'], counts['fp'], counts['fn']), (1, 1, 1))

    def test_malformed_output_becomes_missing_values_not_perfect_nulls(self):
        counts, _ = metrics.score_example({'records': [{'name': 'Alice', 'absent': None}]}, None, [['name', 'absent']])
        self.assertEqual((counts['tp'], counts['fn'], counts['correct']), (0, 1, 0))
        with self.assertRaises(ValueError):
            metrics.parse_json('{"records":[],"records":[]}')


if __name__ == '__main__':
    unittest.main()
