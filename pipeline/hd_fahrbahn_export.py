"""Nach P13/Esso die geprüften Straßen und Brücken in die Endausgabe schreiben."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import hd_bruecken37 as bridges
import hd_fahrbahn36 as roads


DATA = Path(__file__).with_name("fahrbahn36")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def plan(sources):
    if not __debug__:
        raise RuntimeError("KN5-Prüfung benötigt Python ohne -O")
    catalog = json.loads((DATA / "stand.json").read_bytes())
    extension = json.loads((DATA / "bruecken37.json").read_bytes())
    if set(extension) != set(bridges.FILES) or len(catalog) != 8:
        raise ValueError("Unvollständiger Straßenstand")
    missing = set(catalog).difference(sources)
    if missing:
        raise ValueError(f"Fehlende Straßenblöcke: {sorted(missing)}")
    fingerprints = {n: digest(sources[n]) for n in catalog}
    for version in ("Export", "P34"):
        if all(fingerprints[n] == row[version]["input"] for n,row in catalog.items()):
            stages = {n: row[version]["output"] for n,row in catalog.items()}
            expected = {n: extension[n][version] if n in extension else stages[n] for n in stages}
            return version, fingerprints, stages, expected
    raise ValueError("Unbekannte oder gemischte Straßenbasis. P36/P37 erneut prüfen.")


def export(sources, dst):
    """Erst alle Blöcke validieren. Niemals Quelldateien oder Paketcache patchen."""
    version, fingerprints, stages, expected = plan(sources)
    targets = {n: dst/n for n in expected}
    changed = []
    for n, file in targets.items():
        if file.is_symlink() or (file.exists() and file.samefile(sources[n])):
            raise ValueError(f"Umgeleitete Ausgabe oder Quelle als Ziel: {file}")
        if not file.is_file() or digest(file) != expected[n]:
            changed.append(n)

    if changed:
        with TemporaryDirectory(prefix=".fahrbahn-", dir=dst) as folder:
            stage = Path(folder)
            for n in changed:
                intermediate = stage/"P36"/n if n in bridges.FILES else stage/n
                intermediate.parent.mkdir(exist_ok=True)
                roads.build(sources[n], intermediate)
                if digest(intermediate) != stages[n]:
                    raise ValueError(f"P36-Profil stimmt nicht mit der geprüften Variante überein: {n}")
                if n in bridges.FILES:
                    # build identifiziert den Standort anhand des Originalnamens.
                    bridges.build(intermediate, stage/n)
                    if digest(stage/n) != expected[n]:
                        raise ValueError(f"P37-Brückenprüfung fehlgeschlagen: {n}")
                    intermediate.unlink()
            if any(digest(sources[n]) != fingerprints[n] for n in expected):
                raise ValueError("Straßenbasis während der Verarbeitung verändert")
            for n in changed:
                os.replace(stage/n, targets[n])
    print(f"Fahrbahn P36 + Brücken P37: {version}, {len(changed)} gebaut, "
          f"{len(expected)-len(changed)} bereits geprüft", flush=True)
    return set(expected)
