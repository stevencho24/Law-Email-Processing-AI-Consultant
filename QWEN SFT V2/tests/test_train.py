"""Causal alignment, exact field masks and split guards; no CUDA/model downloads."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('qwen_training_runner', HERE / 'train.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
torch = runner.torch


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(17, 5)
        self.head = torch.nn.Linear(5, 17)

    def forward(self, input_ids, logits_to_keep, **kwargs):
        hidden = self.embedding(input_ids)
        return SimpleNamespace(logits=self.head(hidden[:, logits_to_keep]))


class TrainingTests(unittest.TestCase):
    def test_each_epoch_covers_every_row_once_and_resume_preserves_next_batch(self):
        rows = list(range(109))
        state = {'epoch': 0, 'next_row': 0}
        epochs = [[], [], []]
        for _ in range(3 * 28):
            checkpoint_state = dict(state)
            group = runner.training_group(rows, state, 4, 42)
            self.assertEqual(group, runner.training_group(rows, checkpoint_state, 4, 42))
            self.assertEqual(state, checkpoint_state)
            epochs[state['epoch']].extend(group)
            state['next_row'] += len(group)
        for epoch in epochs:
            self.assertEqual(sorted(epoch), rows)
        self.assertNotEqual(epochs[0], epochs[1])

    def test_target_only_projection_equals_full_masked_causal_loss_and_gradients(self):
        torch.manual_seed(7)
        model = TinyModel()
        row = {'input_ids': [1, 2, 3, 4, 5, 6], 'labels': [-100, -100, 3, -100, 5, 6], 'attention_mask': [1] * 6}
        selected, count = runner.causal_loss(model, row, 'cpu')
        selected.backward()
        gradients = [p.grad.detach().clone() for p in model.parameters()]
        model.zero_grad()
        ids = torch.tensor([row['input_ids']])
        logits = model.head(model.embedding(ids))[:, :-1]
        expected = torch.nn.functional.cross_entropy(logits.reshape(-1, 17), torch.tensor(row['labels'][1:]), ignore_index=-100, reduction='sum')
        expected.backward()
        self.assertEqual(count, 3)
        self.assertTrue(torch.allclose(selected, expected))
        for param, actual in zip(model.parameters(), gradients):
            self.assertTrue(torch.allclose(param.grad, actual, atol=1e-6))

    def test_accumulation_uses_supervised_token_weights(self):
        model = TinyModel()
        rows = [{'input_ids': [1, 2, 3], 'labels': [-100, 2, 3], 'attention_mask': [1] * 3},
                {'input_ids': [4, 5, 6], 'labels': [-100, -100, 6], 'attention_mask': [1] * 3}]
        terms = [runner.causal_loss(model, r, 'cpu') for r in rows]
        normalized = sum(loss for loss, n in terms) / sum(n for loss, n in terms)
        self.assertEqual(sum(n for loss, n in terms), 3)
        self.assertTrue(torch.isfinite(normalized))

    def test_dataset_integrity_rejects_prompt_loss_and_wrong_fold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def write(prompt_bad=False, purpose_bad=False):
                for split in ('train', 'validation'):
                    row = {'id': split + ':001:01', 'category': '01', 'purpose': 'training' if split == 'train' else 'evaluation_only',
                        'input_ids': [1, 2], 'attention_mask': [1, 1], 'labels': [-100, 2], 'input_tokens': 1, 'combined_tokens': 2}
                    if split == 'train' and prompt_bad: row['labels'][0] = 1
                    if split == 'validation' and purpose_bad: row['purpose'] = 'training'
                    (root / (split + '.jsonl')).write_text(json.dumps(row) + '\n')
                runner.save(root / 'dataset_snapshot.json', {'counts': {'train': 1, 'validation': 1},
                    'dataset_sha256': {split + '.jsonl': runner.digest(root / (split + '.jsonl')) for split in ('train', 'validation')}})
            write(); rows, _ = runner.load_rows(root)
            self.assertEqual(rows['train'][0]['_supervised'], 1)
            write(prompt_bad=True)
            with self.assertRaisesRegex(ValueError, 'Prompt tokens'):
                runner.load_rows(root)
            write(purpose_bad=True)
            with self.assertRaisesRegex(ValueError, 'Fold-purpose'):
                runner.load_rows(root)
            write(); (root / 'train.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                runner.load_rows(root)


if __name__ == '__main__':
    unittest.main()
