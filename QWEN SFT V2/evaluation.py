"""Masked, normalized exact-value field metrics; offline greedy generation only."""
from collections import Counter, defaultdict
from datetime import date
import json
import re
import time
import unicodedata


def canonical(value):
    if isinstance(value, str):
        return ('str', re.sub(r'\s+', ' ', unicodedata.normalize('NFC', value)).strip().casefold())
    if isinstance(value, list):
        return ('list', tuple(sorted(canonical(v) for v in value)))
    if isinstance(value, dict):
        return ('dict', tuple(sorted((k, canonical(v)) for k, v in value.items())))
    return (type(value).__name__, value)


def parse_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def valid_schema(value, schema, root=None):
    """Validate the frozen values-only schema vocabulary without extra dependencies."""
    root = root or schema
    if '$ref' in schema:
        return valid_schema(value, root['$defs'][schema['$ref'].split('/')[-1]], root)
    if 'anyOf' in schema:
        return any(valid_schema(value, part, root) for part in schema['anyOf'])
    kind = schema.get('type')
    types = {'object': dict, 'array': list, 'string': str, 'boolean': bool, 'null': type(None)}
    if kind not in types or type(value) is not types[kind]:
        return False
    if kind == 'object':
        properties = schema['properties']
        return (set(schema.get('required', [])) <= set(value) and
            (schema.get('additionalProperties', True) or set(value) <= set(properties)) and
            all(valid_schema(v, properties[k], root) for k, v in value.items() if k in properties))
    if kind == 'array':
        return all(valid_schema(v, schema['items'], root) for v in value)
    if kind == 'string' and 'pattern' in schema:
        try:
            return bool(re.search(schema['pattern'], value)) and bool(date.fromisoformat(value))
        except ValueError:
            return False
    return True


def assignment(weights):
    """Maximum-weight rectangular matching (columns >= rows), including dummy records."""
    n, m = len(weights), len(weights[0]) if weights else 0
    u, v, p, way = [0] * (n+1), [0] * (m+1), [0] * (m+1), [0] * (m+1)
    for i in range(1, n+1):
        p[0] = i
        j, minima, used = 0, [float('inf')] * (m+1), [False] * (m+1)
        while True:
            used[j] = True
            row, delta, nxt = p[j], float('inf'), 0
            for k in range(1, m+1):
                if not used[k]:
                    cost = -weights[row-1][k-1] - u[row] - v[k]
                    if cost < minima[k]:
                        minima[k], way[k] = cost, j
                    if minima[k] < delta:
                        delta, nxt = minima[k], k
            for k in range(m+1):
                if used[k]:
                    u[p[k]] += delta; v[k] -= delta
                else:
                    minima[k] -= delta
            j = nxt
            if not p[j]:
                break
        while j:
            p[j] = p[way[j]]
            j = way[j]
    return {p[j]-1: j-1 for j in range(1, m+1) if p[j]}


def score_example(expected, predicted, scored_fields):
    gold = expected['records']
    records = predicted.get('records', []) if isinstance(predicted, dict) else []
    records = [r if isinstance(r, dict) else {} for r in records] if isinstance(records, list) else []
    factor = sum(map(len, scored_fields)) + 1
    weights = [[sum((factor if target[f] is not None else 1) for f in scored_fields[i]
        if f in record and canonical(target[f]) == canonical(record[f])) for record in records] + [0] * len(gold)
        for i, target in enumerate(gold)]
    matched = assignment(weights)
    counts, details, used = Counter(), [], set()
    for i, target in enumerate(gold):
        j = matched[i]
        record = records[j] if j < len(records) else {}
        if j < len(records):
            used.add(j)
        for field in scored_fields[i]:
            truth, guess = target[field], record.get(field)
            correct = field in record and canonical(truth) == canonical(guess)
            counts.update(fields=1, correct=int(correct), tp=int(truth is not None and correct),
                fp=int(guess is not None and not correct), fn=int(truth is not None and not correct),
                tn=int(truth is None and correct))
            details.append({'record': i, 'predicted_record': j if j < len(records) else None,
                'field': field, 'expected': truth, 'predicted': guess, 'correct': correct})
    eligible = set().union(*map(set, scored_fields))
    for j, record in enumerate(records):
        if j not in used:
            counts['fp'] += sum(record.get(f) is not None for f in eligible)
            counts['extra_records'] += 1
    counts['masked_fields'] = sum(len(r)-len(f) for r, f in zip(gold, scored_fields))
    return counts, details


def rates(counts):
    c = dict(counts)
    for key in ('tp', 'fp', 'fn', 'fields', 'correct', 'emails', 'json_valid', 'schema_valid'):
        c.setdefault(key, 0)
    c.update(precision=c['tp']/(c['tp']+c['fp']) if c['tp']+c['fp'] else None,
        recall=c['tp']/(c['tp']+c['fn']) if c['tp']+c['fn'] else None,
        f1=2*c['tp']/(2*c['tp']+c['fp']+c['fn']) if 2*c['tp']+c['fp']+c['fn'] else None,
        field_accuracy=c['correct']/c['fields'] if c['fields'] else None)
    return c


def generate_metrics(model, rows, tokenizer, contract, output, writer, step, split, max_new_tokens, save):
    import torch
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{split}_step_{step:06d}.jsonl'
    summary = output.parent / 'field_metrics.json'
    history = json.loads(summary.read_text()) if summary.exists() else []
    previous = next((r for r in history if r['step'] == step and r['split'] == split), None)
    if previous:
        return previous
    if path.exists():
        path.rename(path.with_suffix(f'.partial-{time.time_ns()}.jsonl'))
    model.eval()
    totals, categories = Counter(), defaultdict(Counter)
    with path.open('x') as log, torch.inference_mode():
        path.chmod(0o600)
        for i, row in enumerate(rows, 1):
            start = time.monotonic()
            prefix = row['input_ids'][:row['input_tokens']]
            ids = torch.tensor([prefix], dtype=torch.long, device='cuda')
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, logits_to_keep=1,
                pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None, top_k=None)
            tokens = generated[0, len(prefix):].tolist()
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            parsed, error = None, None
            try:
                parsed = parse_json(text)
            except (ValueError, TypeError) as exc:
                error = str(exc)
            schema_ok = parsed is not None and valid_schema(parsed, contract['schemas'][row['category']])
            target = json.loads(row['messages'][-1]['content'])
            counts, fields = score_example(target, parsed, contract['examples'][row['id']]['scored_fields'])
            counts.update(emails=1, json_valid=int(error is None), schema_valid=int(schema_ok))
            categories[row['category']].update(counts); totals.update(counts)
            event = {'id': row['id'], 'category': row['category'], 'step': step, 'split': split,
                'input_tokens': len(prefix), 'output_tokens': len(tokens), 'latency_seconds': time.monotonic()-start,
                'at_output_limit': len(tokens) == max_new_tokens, 'raw_output': text, 'parse_error': error,
                'schema_valid': schema_ok, 'metrics': rates(counts), 'fields': fields}
            log.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n'); log.flush()
            del generated, ids
            print('GENERATED_EVAL', split, step, i, '/', len(rows), row['category'],
                'schema_valid', schema_ok, flush=True)
    result = {'step': step, 'split': split, 'scoring': contract['scoring'], 'overall': rates(totals),
        'by_category': {category: rates(counts) for category, counts in sorted(categories.items())},
        'predictions': str(path)}
    history.append(result); save(summary, history)
    for category, values in {'overall': result['overall'], **result['by_category']}.items():
        for key in ('precision', 'recall', 'f1', 'field_accuracy'):
            if values[key] is not None:
                writer.add_scalar(f'{split}_fields/{category}/{key}', values[key], step)
        writer.add_scalar(f'{split}_fields/{category}/schema_valid_rate', values['schema_valid']/values['emails'], step)
    writer.flush()
    return result
