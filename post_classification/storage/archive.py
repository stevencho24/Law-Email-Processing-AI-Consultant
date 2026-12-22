"""Local original archive and openpyxl template exports; no model-authored Excel."""
from copy import copy
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
from uuid import uuid4


def digest(path): return sha256(Path(path).read_bytes()).hexdigest()


def private_json(path, value, *, replace=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists() and not replace:
        if json.loads(path.read_text()) == value: return path
        raise FileExistsError(path)
    temp = path.with_name('.' + path.name + '.' + uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n'); temp.chmod(0o600)
    temp.replace(path); return path


def safe_name(name):
    return re.sub(r'[^\w .()\-]', '_', str(name).replace('\\', '/').rsplit('/', 1)[-1])[:180] or 'unnamed'


def email_folder_name(subject, email_id):
    stem = safe_name(subject).encode('utf-8')[:160].decode('utf-8', errors='ignore')
    return f'{stem}__{email_id[:16]}'


class Archive:
    def __init__(self, root):
        self.root = Path(root).resolve(); self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def shared_schema(self, registry, folder):
        """Immutable versioned definitions/layout shared by every email in this archive."""
        target = self.root / 'shared_schemas' / registry.version
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        workbook = target / 'workbook.xlsx'
        if not workbook.exists():
            temp = target / ('.workbook-' + uuid4().hex)
            shutil.copyfile(registry.path, temp); temp.chmod(0o600)
            if digest(temp) != registry.digest: raise ValueError('Schema workbook changed')
            os.replace(temp, workbook)
        if digest(workbook) != registry.digest: raise ValueError('Shared workbook changed')
        snapshot = private_json(target / 'registry.json', {**registry.snapshot(), 'workbook': 'workbook.xlsx'})
        return workbook, {'path': os.path.relpath(snapshot, folder), 'sha256': digest(snapshot),
                          'workbook_sha256': registry.digest, 'class11': registry.class11}

    def ingest(self, path, received=None, subject=None):
        path = Path(path).resolve(); email_id = digest(path)
        date = received or datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        folder = self.root / 'records' / email_folder_name(subject or path.stem, email_id)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        private_json(folder / 'source.json', {'path': str(path), 'sha256': email_id})
        return email_id, folder, path

    def index(self, folder, assigned, subject):
        """One real record; subject-named links under every assigned class."""
        name = email_folder_name(subject, Path(folder).name.rsplit('__',1)[-1])
        for category in assigned:
            parent = self.root / 'by_class' / category
            parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            link = parent / name
            target = os.path.relpath(folder, parent)
            if link.is_symlink():
                if os.readlink(link) != target: raise ValueError('Class index collision')
            elif link.exists(): raise ValueError('Class index path occupied')
            else: link.symlink_to(target, target_is_directory=True)

    def work_folder(self, folder, key, mode):
        """Readable attempt names; full configuration fingerprints remain in JSON."""
        parent = Path(folder) / 'work'; parent.mkdir(exist_ok=True, mode=0o700)
        for candidate in parent.iterdir():
            config = candidate / 'configuration.json'
            if config.is_file():
                value = json.loads(config.read_text())
                if sha256(json.dumps(value, sort_keys=True).encode()).hexdigest() == key:
                    return candidate
        number = 1 + max([int(p.name.split('_')[1]) for p in parent.iterdir()
                          if re.match(r'^attempt_\d+_', p.name)] or [0])
        target = parent / f'attempt_{number:03d}_{mode}_{key[:10]}'
        target.mkdir(exist_ok=True, mode=0o700)
        return target

    def attachment(self, folder, index, name, data):
        target = Path(folder) / 'attachments' / f'{index:04d}_{safe_name(name)}'
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if target.exists():
            if target.read_bytes() != data: raise ValueError('Attachment bytes changed on resume')
        else:
            with target.open('xb') as stream: stream.write(data)
            target.chmod(0o600)
        return target

    def publish(self, folder, result, registry, version, status):
        """Only complete result/Excel pairs become visible as a revision directory."""
        versions = Path(folder) / 'versions'; versions.mkdir(exist_ok=True, mode=0o700)
        token = uuid4().hex[:12]
        pending = versions / ('.pending-' + token); pending.mkdir(mode=0o700)
        payload = {**result, 'version': version, 'review_status': status}
        private_json(pending / 'extraction.json', payload)
        excel = pending / f'{status.lower()}_email_v{version:04d}.xlsx'
        export_excel(excel, payload, registry, Path(folder))
        final = versions / f'v{version:04d}_{status.lower()}_{token}'
        pending.rename(final)
        return final / 'extraction.json', final / excel.name

    def manifest(self, folder, state, email_id):
        folder = Path(folder)
        files = []
        for path in sorted(folder.rglob('*')):
            if not path.is_file() or path.name.startswith('.') or path.name == 'manifest.json': continue
            if any(p.startswith('.pending-') for p in path.relative_to(folder).parts): continue
            files.append({'path': path.relative_to(folder).as_posix(), 'size': path.stat().st_size, 'sha256': digest(path)})
        private_json(folder / 'manifest.json', {'email_id': email_id, 'message': state.message(email_id),
                     'versions': state.versions(email_id), 'files': files}, replace=True)

    def verify(self, folder, paths=None, expected=None):
        folder = Path(folder).resolve(); manifest = folder / 'manifest.json'
        if not manifest.exists(): raise ValueError('Archive manifest missing')
        if (folder / 'source.json').exists():
            source = json.loads((folder / 'source.json').read_text())
            if digest(source['path']) != source['sha256']: raise ValueError('Referenced original changed')
        known = {r['path']: r['sha256'] for r in json.loads(manifest.read_text())['files']}
        for path, checksum in (expected or {}).items():
            known[Path(path).resolve().relative_to(folder).as_posix()] = checksum
        if paths is None: paths = [folder / relative for relative in known]
        for path in paths:
            path = Path(path).resolve(); relative = path.relative_to(folder).as_posix()
            if relative not in known or digest(path) != known[relative]: raise ValueError('Archive integrity check failed: ' + relative)
        for relative in known:
            if relative.endswith('/extraction.json'):
                result = json.loads((folder / relative).read_text())
                ref = result.get('schema_registry', {})
                if 'path' not in ref: continue  # historical embedded registry
                for name, checksum in [(ref['path'], ref['sha256']),
                                       (result['schema_template'], ref['workbook_sha256'])]:
                    shared = (folder / name).resolve()
                    if not shared.is_relative_to(self.root / 'shared_schemas') or digest(shared) != checksum:
                        raise ValueError('Shared schema integrity check failed: ' + name)


def put(cell, value):
    """Force text for model/source content: strings beginning '=' must not become formulas."""
    if value is None: cell.value = None
    elif isinstance(value, (bool, int, float)): cell.value = value
    else:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if len(text) > 32767: raise ValueError('Value exceeds Excel cell limit; retain full JSON and split record for export')
        cell.value = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text); cell.data_type = 's'


def export_excel(path, result, registry, folder):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.pagebreak import Break
    book = load_workbook(registry.path)
    wanted = result['categories']; approved = result['review_status'] == 'APPROVED'
    metadata_categories = result.get('metadata_only_categories', ['11'])
    for sheet in list(book):
        if sheet.title not in [registry.sheets.get(c) for c in wanted if c not in metadata_categories]: book.remove(sheet)
    for category in wanted:
        if category not in metadata_categories: continue
        sheet = book.create_sheet(registry.sheets.get(category, '11 Others'))
        for col, value in enumerate(['Field', 'Format', 'Value', 'Review status', 'Source', 'Validation'], 1): put(sheet.cell(4, col), value)
        headers = result.get('headers', {})
        values = [('Request type', result.get('request_type'), 'classification:request_brief'),
                  ('Subject', result['email']['subject'], 'email:subject'),
                  ('Recipient', headers.get('To'), 'email:To'),
                  ('Sender', headers.get('From'), 'email:From'),
                  ('CC', headers.get('Cc'), 'email:Cc'),
                  ('Date', headers.get('Date'), 'email:Date')]
        body = result['email']['full_body']
        values += [(f'Body {i//1500+1}', body[i:i+1500], 'email:body') for i in range(0, len(body), 1500)]
        for row, (name, value, source) in enumerate(values, 5):
            for col, text in enumerate([name, 'Text', value, result['review_status'], source, 'Human routing; no patent extraction'], 1): put(sheet.cell(row, col), text)
        put(sheet['A1'], f'{category} — email metadata only')
    for category in wanted:
        sheet = book['11 Others' if category == '11' else registry.sheets[category]]
        if category not in metadata_categories:
            definitions = registry.definitions(category)
            # Keep original A/B/C and any notes columns; append operational review columns.
            review_col = max(sheet.max_column, 4) + 1
            height = max(sheet.max_row, max(d.row for d in definitions)) + 3
            template = [(c.row, c.column, c.value, copy(c._style), c.number_format, copy(c.alignment))
                        for row in sheet for c in row]
            records = result['extractions'][category]['records'] or [{'matter_ref': None, 'record_ref': None, 'fields': {}}]
            for n, record in enumerate(records):
                offset = n * height
                if n:
                    for row, col, value, style, number_format, alignment in template:
                        cell = sheet.cell(row + offset, col); cell._style = copy(style)
                        cell.number_format = number_format; cell.alignment = copy(alignment); put(cell, value)
                    sheet.row_breaks.append(Break(id=offset))
                for row in range(5 + offset, height + offset): sheet.cell(row, 3).value = None
                for i, heading in enumerate(['Field status', 'Evidence / source location', 'Validation', 'Review status','Notes'], review_col):
                    put(sheet.cell(4 + offset, i), heading)
                for d in definitions:
                    cell = record['fields'].get(d.key, {'value': None, 'status': 'missing', 'evidence': [], 'candidates': []})
                    row = d.row + offset
                    put(sheet.cell(row, 3), cell['value'])
                    put(sheet.cell(row, review_col), cell['status'])
                    refs = []
                    for ev in cell.get('evidence', []):
                        refs.append(f'{ev["source_path"] or ev["source_id"]} / page {ev.get("page")} / {ev["block_id"]} / cell {ev.get("cell")}: {ev["quote"]}')
                    if cell.get('candidates'):
                        refs.append('Alternatives: ' + json.dumps(cell['candidates'], ensure_ascii=False))
                    evidence_text = '\n'.join(refs)
                    # Full evidence always lives in JSON; large references explicitly point there.
                    if len(evidence_text) > 30000: evidence_text = evidence_text[:29000] + '\n[Full evidence in extraction.json]'
                    put(sheet.cell(row, review_col + 1), evidence_text)
                    if cell.get('evidence'):
                        ev = cell['evidence'][0]
                        if ev.get('source_path'):
                            target = (folder / ev['source_path']).resolve()
                            if (target.is_relative_to(folder.resolve()) or target == (folder/result['original_path']).resolve()) and target.is_file():
                                sheet.cell(row, review_col + 1).hyperlink = os.path.relpath(target, Path(path).parent) + (f'#page={ev["page"]}' if ev.get('page') else '')
                    put(sheet.cell(row, review_col + 2), '; '.join(cell.get('issues', [])) or
                        ('Literal evidence checked; semantic review required' if cell['value'] is not None else 'No populated value'))
                    put(sheet.cell(row, review_col + 3), result['review_status'])
                    put(sheet.cell(row, review_col + 4), cell.get('notes') or
                        ('Conflicting values preserved; review the alternatives in the evidence column.' if cell.get('candidates') else None))
                put(sheet.cell(1 + offset, review_col), f'{result["review_status"]} | v{result["version"]} | record {n+1}')
                put(sheet.cell(2 + offset, review_col), 'Matter: ' + str((record.get('matter_ref') or {}).get('value')))
                put(sheet.cell(2 + offset, review_col+1), 'Request type')
                put(sheet.cell(2 + offset, review_col+2), result.get('request_type'))
            for col in range(review_col, review_col + 5): sheet.column_dimensions[get_column_letter(col)].width = 38
        validation = result.get('validation', {})
        put(sheet['A3'], f'{result["review_status"]} | schema {registry.version} | email {result["email_id"]} | '
            f'{len(validation.get("issues", []))} validation issues | {len(validation.get("source_issues", {}))} incomplete sources')
        sheet.merge_cells('A3:D3')
        put(sheet['E3'], 'Full values, evidence, validation and review history: extraction.json')
        sheet['E3'].hyperlink = 'extraction.json'
        sheet['A3'].font = Font(bold=True, color='FFFFFF')
        sheet['A3'].fill = PatternFill('solid', fgColor='23734D' if approved else 'A15B00')
        sheet.freeze_panes = 'C5'; sheet.sheet_view.showGridLines = False
        sheet.column_dimensions['A'].width = 45; sheet.column_dimensions['B'].width = 32; sheet.column_dimensions['C'].width = 65
        sheet.print_options.horizontalCentered = True
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation = 'landscape'; sheet.page_setup.fitToWidth = 1; sheet.page_setup.fitToHeight = 0
        for row in sheet:
            for cell in row:
                cell.alignment = Alignment(vertical='top', wrap_text=True)
            lines = 1
            for cell in row:
                if cell.value is None: continue
                width = sheet.column_dimensions[cell.column_letter].width
                for merged in sheet.merged_cells.ranges:
                    if cell.coordinate in merged and cell.row == merged.min_row and cell.column == merged.min_col:
                        width = sum(sheet.column_dimensions[get_column_letter(c)].width for c in range(merged.min_col, merged.max_col+1))
                lines = max(lines, sum(max(1, math.ceil(len(part)/max(8, int(width*.82)))) for part in str(cell.value or '').split('\n')))
            sheet.row_dimensions[row[0].row].height = min(400, max(22, lines * 16 + 6))
        # Location hyperlinks are explicit, local, and never generated from untrusted model text.
        sheet['A1'].hyperlink = os.path.relpath(folder / result['original_path'], Path(path).parent)
    book.save(path); book.close(); Path(path).chmod(0o600)
