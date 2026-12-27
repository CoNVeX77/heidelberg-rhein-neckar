"""Brücken und Unterführungen, letzte Abschlussstufe.

Setzt auf fertigen Modellen auf und ändert dort nur Höhen vorhandener Eckpunkte (Ausnahme: Wandflächen, siehe unten):
- Brüstungen, die in einem Nachbardeck, Nachbargleis oder mitten in einer gleich hohen Fahrbahn stehen, unter das Deck
- Übergangsplatten bündig, Zufahrten an das Deckende angeglichen (nie das Deck selbst)
- sechs Brücken auf neuem Höhenprofil, einzelne versenkte Wände und Pfeilerfüße, abgesenkte Straßen unter niedrigen Brücken
- Geländespitzen unter und neben Brücken, zu dicke Überbauten über niedrigen Durchfahrten, Hohlweg unter der B 292
- Stützwandflächen, die dabei flach auf Spurhöhe zu liegen kommen (bruecken39/wandtyp.json), wechseln aus dem Netz 1WALL_level
  in ein befahrbares Netz 1GRASS_level_<block>; nur in diesen Dateien ändert sich die Größe
Dazu kommen die Zusatzmodelle bruecken*.kn5 (Gesims, Geländer, Widerlager, Flügelmauern, Pfeilerköpfe, Leitwände, Asphaltkeile, Ausgleichsflächen).
Beides erzeugt pipeline/bruecken39/ aus dem Wegenetz und den fertigen Modellen.

  python hd_bruecken.py KARTENORDNER ZIEL [ZUSATZMODELLE]     nur geänderte Dateien nach ZIEL, Listen bleiben unberührt"""
import hashlib
import json
import lzma
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HIER = Path(__file__).resolve().parent
DATEN = HIER / "bruecken39" / "korr.pkl.xz"
LISTE = dict(bruecken=["komplett"], bruecken_heidelberg=["heidelberg"], bruecken_autobahn=["autobahn"],
             bruecken_hockenheim=["hockenheim_alt", "hockenheim_alt_schik", "hockenheim_gp"])


def eintragen(text, name):
    """Modellliste um NAME.kn5 ergänzen, Zeilenenden bleiben. Doppelt eintragen geht nicht."""
    if re.search(rf"(?m)^FILE={re.escape(name)}\.kn5\r?$", text):
        return text
    nl = "\r\n" if "\r\n" in text else "\n"
    i = max(map(int, re.findall(r"\[MODEL_(\d+)\]", text))) + 1
    return text.rstrip() + nl * 2 + nl.join([f"[MODEL_{i}]", f"FILE={name}.kn5", "POSITION=0,0,0", "ROTATION=0,0,0", ""])


def _aktiv(dst):
    """-> {Zusatzmodell: vorhandene Modelllisten}"""
    r = {n: [p for p in (Path(dst) / f"models_{l}.ini" for l in listen) if p.is_file()] for n, listen in LISTE.items()}
    return {n: p for n, p in r.items() if p}


def zusatz(dst, ordner, modelle=None):
    if modelle is None:
        from config import BUILD
        modelle = BUILD / "abschluss"
    summen = json.loads(DATEN.with_name("zusatz.json").read_text(encoding="utf-8"))      # nicht im Repo, deshalb Prüfsummen
    for name in _aktiv(dst):
        q = Path(modelle) / f"{name}.kn5"
        if hashlib.sha256(q.read_bytes()).hexdigest() != summen[name]:
            raise SystemExit(f"Brücken: {q} passt nicht zu bruecken39/korr.pkl.xz")
        shutil.copyfile(q, Path(ordner) / f"{name}.kn5")


def listen(dst):
    """Zusatzmodelle in die Modelllisten der vorhandenen Layouts eintragen"""
    for name, dateien in _aktiv(dst).items():
        for p in dateien:
            p.write_bytes(eintragen(p.read_bytes().decode("utf-8"), name).encode("utf-8"))


def anwenden(dst, ordner, modelle=None, procs=6):
    """Geänderte Kopien nach ORDNER -> {Datei: Zahl der bewegten Eckpunkte je Art}"""
    sys.path.insert(0, str(HIER / "bruecken39"))
    import reparatur
    dst, ordner = Path(dst), Path(ordner)
    korr = ordner / "korr.pkl"
    korr.write_bytes(lzma.decompress(DATEN.read_bytes()))
    auftraege = reparatur.auftraege(dst, ordner, korr)
    with ProcessPoolExecutor(procs) as p:
        bericht = {n: z for n, z in p.map(reparatur.datei, auftraege) if z}
    korr.unlink()
    # Wandflächen auf Spurhöhe umtypen. Jeder Punkt muss sein Dreieckspaar finden, sonst bricht wandtyp.umtypen ab.
    wand = DATEN.with_name("wandtyp.json")
    if wand.is_file():
        import wandtyp
        for n, punkte in json.loads(wand.read_text(encoding="utf-8")).items():
            if not (dst / n).is_file():
                continue
            if not (ordner / n).is_file():
                raise SystemExit(f"Brücken: {n} steht in wandtyp.json, die Stufe hat die Datei aber nicht geändert")
            bericht[n]["wandtyp"] = wandtyp.umtypen(ordner / n, punkte)[2]
    # Die Punkte werden über ihre Lage gefunden. Weicht die Geometrie ab, bleiben sie still stehen, deshalb der Vergleich.
    soll = json.loads(DATEN.with_name("soll.json").read_text(encoding="utf-8"))
    anders = [n for n in soll if (dst / n).is_file() and bericht.get(n) != soll[n]]
    if anders:
        print(f"Brücken: {len(anders)} Modelle weichen von der Vorlage ab, bruecken39 neu rechnen: {anders[:5]}", flush=True)
    zusatz(dst, ordner, modelle)
    return bericht


if __name__ == "__main__":
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    print(len(anwenden(*sys.argv[1:4])), "Modelle geändert")
