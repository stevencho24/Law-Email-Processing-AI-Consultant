"""Experiment-local compact citations and rank-first packing; shared retrieval is read-only."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
import json
import time
from typing import Annotated

from pydantic import Field, create_model

from post_classification.extraction.pipeline import extraction_sources
from post_classification.extraction.schemas import Strict
from post_classification.experiments.hybrid_retrieval.retrieval import (
    canonical, closure, eligible_units, email_body, explicit_entities, separate_thread)


class CompactEvidence(Strict):
    chunk_id: int = Field(ge=0)
    block_ids: list[Annotated[int, Field(ge=1)]] = Field(min_length=1)


class CompactCandidate(Strict):
    value: str | bool | int | float | list[str] | None
    sources: list[CompactEvidence]


class CompactField(Strict):
    sources: list[CompactEvidence]
    interpretation: str
    value: str | bool | int | float | list[str] | None
    alternatives: list[CompactCandidate]


def generation_model(registry, category):
    fields = {}
    for definition in registry.definitions(category):
        if definition.key == 'request_type':
            continue
        typ = {'text': str, 'date': str, 'list': list[str], 'boolean': bool}[definition.kind]
        fields[definition.key] = (create_model('CompactValue_' + definition.kind,
            __base__=CompactField, value=(typ | None, ...)), ...)
    values = create_model('CompactFields_' + category, __base__=Strict, **fields)
    record = create_model('CompactRecord_' + category, __base__=Strict,
        matter_ref=(CompactCandidate | None, ...), record_ref=(CompactCandidate | None, ...), fields=(values, ...))
    return create_model('CompactAssignments_' + category, __base__=Strict, records=(list[record], ...))


def compact_system(original):
    replacements = {
        'using source_id and block_id.': 'using integer chunk_id and block_ids.',
        'Cite only supplied source/block IDs.': 'Cite only supplied integer chunk_id/block_ids associations.'}
    for old, new in replacements.items():
        if original.count(old) != 1:
            raise ValueError('Frozen instruction anchor changed: ' + old)
        original = original.replace(old, new)
    return original + '''
EVIDENCE FORMAT: Each block is tagged [B<integer> C<chunk integers>]. C0 is mandatory email/inventory/task context. Return sources as [{"chunk_id":2,"block_ids":[42,43]}], choosing a listed chunk that contains each cited block. Cite the evidence actually used for each value, including alternative values; retrieval rankings are not evidence. FIELD RETRIEVAL HINTS lists retained chunks in RRF order per field. These are hints, not restrictions: consult any retained block. Do not treat a relevant chunk as sufficient support without reading it.'''


class Catalog:
    """Stable per-email IDs, independent of category, budget or model predictions."""
    def __init__(self, units, context, chunks, config):
        self.units = units
        self.context = context
        self.full_lookup = extraction_sources(units, context)[2]
        self.ids = {key: i for i, key in enumerate(self.full_lookup, 1)}
        self.by_id = {i: self.full_lookup[key] for key, i in self.ids.items()}
        self.eligible, mandatory = eligible_units(units, context)
        self.available = {(u['source_id'], u['block_id']) for u in self.eligible}
        self.mandatory = [(u['source_id'], u['block_id']) for u in mandatory]
        self.actions = [k for k in self.full_lookup if k[0] == 'classification' and k[1].startswith('actions:')]
        self.filenames = [k for k in self.full_lookup if k[1] == 'filename']
        self.mandatory_ids = {self.ids[k] for k in self.mandatory + self.actions + self.filenames}
        sources = list(dict.fromkeys(u['source_id'] for u in units if u['source_id'] != 'email'))
        self.documents = {sid: i for i, sid in enumerate(sources, 1)}
        self.chunks = {}
        self.original_chunks = {}
        for i, chunk in enumerate(chunks, 1):
            base = {tuple(k) for k in chunk['block_ids']}
            expanded = closure(base, self.eligible, config)
            if not expanded <= self.available:
                raise ValueError('Chunk references evidence outside the frozen eligible sources')
            self.original_chunks[chunk['id']] = i
            self.chunks[i] = {'original_chunk_id': chunk['id'],
                'base_block_ids': sorted(self.ids[k] for k in base),
                'block_ids': sorted(self.ids[k] for k in expanded),
                'expansion_added_block_ids': sorted(self.ids[k] for k in expanded - base)}

    def snapshot(self):
        return {'version': 'compact-evidence-v1', 'id_scope': 'one email, stable across categories',
            'blocks': {str(i): unit for i, unit in self.by_id.items()},
            'documents': self.documents,
            'chunks': {'0': {'role': 'mandatory_context', 'block_ids': sorted(self.mandatory_ids)},
                       **{str(i): row for i, row in self.chunks.items()}}}

    def view(self, selected, rankings):
        candidates = {hit['chunk_id'] for ranks in rankings.values() for hit in ranks['fused']}
        active = {i for i in candidates if set(self.chunks[i]['block_ids']) <= selected}
        guidance = {field: [hit['chunk_id'] for hit in ranks['fused'] if hit['chunk_id'] in active]
                    for field, ranks in rankings.items()}
        membership = defaultdict(list)
        for i in sorted(active):
            for bid in self.chunks[i]['block_ids']:
                membership[bid].append(i)
        return active, guidance, membership

    def render(self, system, selected, rankings):
        active, guidance, membership = self.view(selected, rankings)
        def tag(key, mandatory=False):
            bid = self.ids[key]
            chunks = [0] if mandatory else membership[bid]
            return f'[B{bid} C' + ','.join(map(str, chunks)) + ']'
        lines = ['CURRENT EMAIL / TARGET MATTER CONTEXT']
        for key in self.mandatory:
            label = 'SUBJECT' if key[1] == 'subject' else 'HEADERS' if key[1] == 'headers' else 'CURRENT MESSAGE'
            lines.append(label + ' ' + tag(key, True) + '\n' + self.full_lookup[key]['text'])
        lines.append('SAVED CLASSIFICATION TASK')
        for key in self.actions:
            lines.append(tag(key, True) + '\n' + self.full_lookup[key]['text'])
        lines.append('ATTACHMENT INVENTORY')
        for key in self.filenames:
            lines.append(f'D{self.documents[key[0]]} ' + tag(key, True) + ' ' + self.full_lookup[key]['text'])
        lines.append('FIELD RETRIEVAL HINTS (RRF order; all retained evidence may be used)\n' +
                     json.dumps(guidance, separators=(',', ':'), ensure_ascii=False))
        lines.append('ATTACHMENTS AND QUOTED HISTORY')
        # Render original blocks once; table cells retain row/column order and spans.
        tables = {}
        items = []
        previous = None
        for unit in self.eligible:
            key = (unit['source_id'], unit['block_id'])
            if self.ids[key] not in selected:
                continue
            boundary = (unit['source_id'], unit.get('page'))
            if boundary != previous:
                sid, page = boundary
                items.append('QUOTED HISTORY' if sid == 'email' else
                             f'DOCUMENT D{self.documents[sid]} PAGE {page if page is not None else "unknown"}')
                previous = boundary
            if unit.get('cell') and 'row' in unit and 'column' in unit:
                table = (*boundary, unit['block_id'].split(':cell:')[0])
                if table not in tables:
                    tables[table] = []
                    items.append(tables[table])
                tables[table].append(unit)
            else:
                items.append(tag(key) + '\n' + unit['text'])
        for item in items:
            if isinstance(item, str):
                lines.append(item)
                continue
            rows = defaultdict(list)
            for unit in item:
                rows[unit['row']].append(unit)
            table_lines = ['TABLE']
            for row, cells in sorted(rows.items()):
                rendered = []
                for cell in sorted(cells, key=lambda c: c['column']):
                    key = (cell['source_id'], cell['block_id'])
                    span = (f' (spans {cell.get("row_span",1)} rows/{cell.get("col_span",1)} cols)'
                            if max(cell.get('row_span', 1), cell.get('col_span', 1)) > 1 else '')
                    rendered.append(tag(key) + ' ' + cell['text'].replace('\n', ' / ').replace('|', '\\|') + span)
                table_lines.append(f'row {row+1}: ' + ' | '.join(rendered))
            lines.append('\n'.join(table_lines))
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': '\n\n'.join(lines)}]


def select(index, query_tokens, category, registry, catalog, system, count, budget=8192):
    started = time.perf_counter()
    rankings = {}
    for definition in registry.definitions(category):
        if definition.key == 'request_type':
            continue
        q = category + ':' + definition.key
        ranking = deepcopy(index.rank(q, query_tokens[q]))
        for hits in ranking.values():
            for hit in hits:
                hit['chunk_id'] = catalog.original_chunks[hit['chunk_id']]
        rankings[definition.key] = ranking
    costs = {}
    def cost(ids):
        identity = frozenset(ids)
        if identity not in costs:
            costs[identity] = count(catalog.render(system, identity, rankings))
        return costs[identity]
    mandatory = cost(set())
    audit = {'input_budget': budget, 'config': asdict(index.config), 'rankings': rankings,
        'mandatory_tokens': mandatory, 'mandatory_block_ids': sorted(catalog.mandatory_ids),
        'allocation_order': 'all field rank-1 candidates, then rank-2, then rank-3',
        'full_context_fallback': False}
    if mandatory > budget:
        return {**audit, 'status': 'mandatory_overflow', 'selected_block_ids': [],
                'selection_seconds': time.perf_counter() - started}, None
    entities, unparsed = explicit_entities(separate_thread(email_body(catalog.units, catalog.context))['current_body'])
    def coverage(ids):
        return {e for e in entities if any(canonical(e) in canonical(catalog.by_id[i]['text']) for i in ids)}
    selected = set()
    chosen = []
    decisions = []
    # Exhaust each rank tier before considering lower-ranked evidence. Within a tier,
    # cover the most new same-rank fields per actual incremental serialized token.
    for rank in range(index.config.fused_top_k):
        pool = defaultdict(list)
        for field, ranking in rankings.items():
            if len(ranking['fused']) > rank:
                pool[ranking['fused'][rank]['chunk_id']].append(field)
        while pool:
            options = []
            for cid, fields in pool.items():
                ids = selected | set(catalog.chunks[cid]['block_ids'])
                tokens = cost(ids)
                if tokens <= budget:
                    gain = len(fields)
                    options.append((-gain / max(tokens - cost(selected), 1),
                        -len(coverage(ids) - coverage(selected)), cid, ids, tokens))
            if not options:
                decisions.extend({'rank': rank+1, 'chunk_id': cid, 'fields': fields,
                    'decision': 'budget_excluded', 'proposed_input_tokens': cost(selected | set(catalog.chunks[cid]['block_ids']))}
                    for cid, fields in sorted(pool.items()))
                break
            _, _, cid, ids, tokens = min(options, key=lambda v: v[:3])
            decisions.append({'rank': rank+1, 'chunk_id': cid, 'fields': pool.pop(cid),
                'decision': 'retained', 'input_tokens': tokens, 'added_block_ids': sorted(ids - selected)})
            selected = ids
            if cid not in chosen:
                chosen.append(cid)
    active, guidance, _ = catalog.view(selected, rankings)
    lost = [field for field, row in rankings.items() if row['fused'] and row['fused'][0]['chunk_id'] not in active]
    candidates = {hit['chunk_id'] for row in rankings.values() for hit in row['fused']}
    return {**audit, 'status': 'bounded', 'chosen_chunks': chosen, 'retained_chunk_ids': sorted(active),
        'selected_block_ids': sorted(selected), 'selected_original_block_ids':
            [[u['source_id'], u['block_id']] for u in catalog.eligible if catalog.ids[u['source_id'], u['block_id']] in selected],
        'selected_tokens': cost(selected), 'field_guidance': guidance,
        'fields_losing_top1': lost, 'fields_without_candidates': [f for f, r in rankings.items() if not r['fused']],
        'fields_without_retained_candidate': [f for f, ids in guidance.items() if not ids],
        'candidate_chunks': {str(cid): catalog.chunks[cid] for cid in sorted(candidates)},
        'allocation_decisions': decisions, 'explicit_entities': entities,
        'explicit_entity_gaps': [e for e in entities if e not in coverage(selected)],
        'unparsed_explicit_lists': unparsed, 'selection_seconds': time.perf_counter() - started}, catalog.render(system, selected, rankings)


def resolve(payload, catalog, audit):
    """Preserve values; resolve only model-chosen, valid, actually retained citations."""
    result = deepcopy(payload)
    checks = []
    retained = set(audit['selected_block_ids']) | catalog.mandatory_ids
    active = set(audit['retained_chunk_ids']) | {0}
    def walk(node, path=''):
        if isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f'{path}[{i}]')
        elif isinstance(node, dict):
            if 'sources' in node:
                refs = node['sources']
                resolved = []
                for i, ref in enumerate(refs if isinstance(refs, list) else [refs]):
                    location = f'{path}.sources[{i}]'
                    if (not isinstance(ref, dict) or set(ref) != {'chunk_id', 'block_ids'} or
                        type(ref.get('chunk_id')) is not int or not isinstance(ref.get('block_ids'), list) or not ref['block_ids']):
                        checks.append({'path': location, 'valid': False, 'issue': 'invalid_reference_structure', 'reference': ref})
                        continue
                    cid = ref['chunk_id']
                    members = catalog.mandatory_ids if cid == 0 else set(catalog.chunks.get(cid, {}).get('block_ids', []))
                    seen = set()
                    for bid in ref['block_ids']:
                        known = type(bid) is int and bid in catalog.by_id
                        association = known and bid in members
                        visible = known and bid in retained
                        valid = known and association and visible and cid in active and bid not in seen
                        check = {'path': location, 'chunk_id': cid, 'block_id': bid, 'block_resolves': known,
                            'association_valid': association, 'block_retained': visible, 'chunk_retained': cid in active, 'valid': valid}
                        checks.append(check)
                        if type(bid) is int:
                            seen.add(bid)
                        if valid:
                            unit = catalog.by_id[bid]
                            ref_original = {'source_id': unit['source_id'], 'block_id': unit['block_id']}
                            if ref_original not in resolved:
                                resolved.append(ref_original)
                node['sources'] = resolved
            for name, value in node.items():
                if name != 'sources':
                    walk(value, f'{path}.{name}' if path else name)
    walk(result)
    return result, checks
