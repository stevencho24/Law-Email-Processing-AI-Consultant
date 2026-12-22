"""Small SQLite ledger with immutable revisions and optimistic review concurrency."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from hashlib import sha256
from pathlib import Path
import sqlite3


def now():
    return datetime.now(timezone.utc).isoformat()


class State:
    def __init__(self, root):
        root = Path(root); root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(root / 'state.sqlite', timeout=60)
        (root / 'state.sqlite').chmod(0o600)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS messages (
          email_id TEXT PRIMARY KEY, original_name TEXT NOT NULL, archive_path TEXT NOT NULL,
          created TEXT NOT NULL, status TEXT NOT NULL, error TEXT);
        CREATE TABLE IF NOT EXISTS runs (
          email_id TEXT NOT NULL REFERENCES messages, run_key TEXT NOT NULL, status TEXT NOT NULL,
          classification TEXT, error TEXT, PRIMARY KEY(email_id,run_key));
        CREATE TABLE IF NOT EXISTS versions (
          email_id TEXT NOT NULL REFERENCES messages, version INTEGER NOT NULL, run_key TEXT NOT NULL,
          status TEXT NOT NULL, result_path TEXT NOT NULL, excel_path TEXT NOT NULL,
          validation TEXT NOT NULL, created TEXT NOT NULL, PRIMARY KEY(email_id,version));
        CREATE TABLE IF NOT EXISTS reviews (
          id INTEGER PRIMARY KEY, email_id TEXT NOT NULL, parent_version INTEGER NOT NULL,
          new_version INTEGER NOT NULL, actor TEXT NOT NULL, decision TEXT NOT NULL,
          notes TEXT NOT NULL, created TEXT NOT NULL);
        ''')
        self.db.commit()

    def register(self, email_id, name, path):
        self.db.execute('INSERT OR IGNORE INTO messages VALUES (?,?,?,?,?,NULL)',
                        (email_id, name, str(path), now(), 'ARCHIVED'))
        self.db.commit()
        return Path(self.db.execute('SELECT archive_path FROM messages WHERE email_id=?', (email_id,)).fetchone()[0])

    def stage(self, email_id, key, status, classification=None, error=None):
        self.db.execute('''INSERT INTO runs VALUES (?,?,?,?,?) ON CONFLICT(email_id,run_key)
          DO UPDATE SET status=excluded.status, classification=COALESCE(excluded.classification,runs.classification),error=excluded.error''',
                        (email_id, key, status, json.dumps(classification) if classification is not None else None, error))
        self.db.execute('UPDATE messages SET status=?,error=? WHERE email_id=?', (status, error, email_id))
        self.db.commit()

    def message(self, email_id):
        row = self.db.execute('SELECT * FROM messages WHERE email_id=?', (email_id,)).fetchone()
        if row is None: raise KeyError(email_id)
        return dict(row)

    def latest(self, email_id, run_key=None):
        query = 'SELECT * FROM versions WHERE email_id=?'; args = [email_id]
        if run_key is not None: query += ' AND run_key=?'; args.append(run_key)
        row = self.db.execute(query + ' ORDER BY version DESC LIMIT 1', args).fetchone()
        return dict(row) if row else None

    def versions(self, email_id):
        return [dict(r) for r in self.db.execute('SELECT * FROM versions WHERE email_id=? ORDER BY version', (email_id,))]

    def save(self, email_id, run_key, status, validation, writer, *, expected=None, actor=None, decision=None, notes=''):
        """writer(version) publishes an atomic artifact directory before SQL references it."""
        try:
            self.db.execute('BEGIN IMMEDIATE')
            current = self.latest(email_id)
            number = current['version'] if current else 0
            if expected is not None and expected != number:
                raise ValueError(f'Stale review: expected version {expected}; latest is {number}')
            version = number + 1
            result, excel = writer(version)
            validation = {**validation, 'artifact_sha256': {str(p): sha256(Path(p).read_bytes()).hexdigest() for p in (result, excel)}}
            self.db.execute('INSERT INTO versions VALUES (?,?,?,?,?,?,?,?)',
                            (email_id, version, run_key, status, str(result), str(excel), json.dumps(validation), now()))
            if actor:
                self.db.execute('INSERT INTO reviews(email_id,parent_version,new_version,actor,decision,notes,created) VALUES (?,?,?,?,?,?,?)',
                                (email_id, number, version, actor, decision, notes, now()))
            self.db.execute('UPDATE messages SET status=?,error=NULL WHERE email_id=?', (status, email_id))
            self.db.commit()
            return self.latest(email_id)
        except Exception:
            self.db.rollback(); raise

    def close(self): self.db.close()


@contextmanager
def email_lock(folder):
    """OS lock releases on process death, so interrupted jobs can resume immediately."""
    path = Path(folder) / '.processing.lock'
    with path.open('a+b') as stream:
        if stream.tell() == 0: stream.write(b'0'); stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try: yield
        finally:
            if os.name == 'nt':
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
