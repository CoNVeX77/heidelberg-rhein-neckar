"""Laufübergreifender Paketcache für Heidelberg. Nur Daten, kein ausführbarer Cache."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid


VERSION = 1
FAULTS = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError)


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def key(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def block_key(version, name, source, inputs):
    return key([VERSION, version, name, source, inputs])


def checked(value):
    if not isinstance(value, str) or not re.fullmatch('[a-f0-9]{64}', value):
        raise ValueError('Ungültige Cache-Prüfsumme')
    return value


def filename(name):
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*', name) or name.endswith('.'):
        raise ValueError(f'Ungültiger Dateiname {name!r}')
    return name


def verified_copy(source, target, expected):
    """Prüfen und schreiben in einem Durchgang. Keine Datei mit dem Cache teilen."""
    if source.is_symlink() or not source.is_file():
        raise ValueError(f'Keine reguläre Datei: {source}')
    tmp = target.with_name('.'+uuid.uuid4().hex+'.tmp')
    h = hashlib.sha256()
    try:
        with source.open('rb') as src, tmp.open('xb') as out:
            while chunk := src.read(2**20):
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != checked(expected):
            raise ValueError(f'Abweichende Prüfsumme: {source}')
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


class Store:
    def __init__(self, root):
        if not root.is_absolute() or root.resolve() != root:
            raise ValueError(f'Umgeleiteter Cache-Pfad: {root}')
        self.root = root

    def index(self, kind, value):
        value = checked(value)
        if kind not in ('sets', 'wald', 'objekte'):
            raise ValueError(kind)
        folder = self.root/kind/value[:2]
        if folder.resolve() != folder:
            raise ValueError(f'Umgeleitetes Cache-Verzeichnis: {folder}')
        return folder/(value if kind == 'objekte' else value+'.json')

    def blob(self, value):
        return self.index('objekte', value)

    def put(self, source, value):
        target = self.blob(value)
        if target.is_file() and not target.is_symlink() and digest(target) == value:
            if digest(source) != value:
                raise ValueError(f'Geänderte Bauausgabe: {source}')
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        verified_copy(source, target, value)

    def write(self, kind, value, data):
        target = self.index(kind, value)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(uuid.uuid4().hex+'.tmp')
        record = [VERSION, value, data]
        try:
            with tmp.open('x', encoding='utf-8') as f:
                json.dump(dict(record=record, sha256=key(record)), f)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)

    def read(self, kind, value):
        path = self.index(kind, value)
        if not path.exists():
            return None
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4*1024*1024:
            raise ValueError('Ungültige Indexdatei')
        meta = json.loads(path.read_bytes())
        version, stored, data = meta['record']
        if (version != VERSION or stored != value or key(meta['record']) != meta['sha256']):
            raise ValueError('Abweichender Cache-Index')
        return data

    def ground(self, value, target):
        try:
            h = self.read('wald', value)
            if h is not None:
                verified_copy(self.blob(h), target, h)
            return h
        except FAULTS as exc:
            print(f'Waldboden {target.name} neu berechnen: {exc}', flush=True)
            return None

    def restore(self, value, dest, folders):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        try:
            files = self.read('sets', value)
            if files is None:
                return False
            if not isinstance(files, dict) or set(files) != set(folders):
                raise ValueError('Paketgruppen unvollständig')
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix='cache-') as tmp:
                candidate = Path(tmp)/'pakete'
                for group in folders:
                    folder = candidate/group
                    folder.mkdir(parents=True)
                    entries = files[group]
                    if not isinstance(entries, dict) or 'stand.json' not in entries:
                        raise ValueError('Paketmanifest fehlt')
                    for name, h in entries.items():
                        verified_copy(self.blob(h), folder/filename(name), h)
                    for name, pair in json.loads((folder/'stand.json').read_bytes()).items():
                        if entries[filename(name)] != checked(pair[1]):
                            raise ValueError('Unpassende Paketdatei')
                candidate.rename(dest)
            return True
        except FAULTS as exc:
            print(f'Gemeinsamer Cache verworfen: {exc}', flush=True)
            return False

    def publish(self, value, source, folders, block_keys):
        files = {}
        for group in folders:
            folder = source/group
            manifest = json.loads((folder/'stand.json').read_bytes())
            entries = {filename(n):checked(pair[1]) for n,pair in manifest.items()}
            for path in folder.iterdir():
                if path.name not in entries and path.suffix in ('.dds', '.json'):
                    entries[filename(path.name)] = digest(path)
            for name, h in entries.items():
                self.put(folder/name, h)
            files[group] = entries
        # Erst nach vollständiger Prüfung veröffentlichen. Parallele Leser sehen nur fertige Daten.
        for name, block in block_keys.items():
            self.write('wald', block, files['13'][name])
        self.write('sets', value, files)
