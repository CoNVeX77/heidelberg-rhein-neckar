"""Ortsstraßen Reichartshausen in einen fertigen Export einsetzen.

- zwei Zusatzmodelle: reichartshausen_strassen.kn5 (85 Wege, Gehwege, Gelände, berichtigter Minikreisel und Ortsmitte),
  reichartshausen_ausstattung.kn5 (Laternen, Bäume, Autos, Kanaldeckel, mit dem Gelände versetzte Schilder)
- blendet in den vorhandenen Modellen aus, was sie ersetzen, nur über Indexlisten wie hd_emmertsgrund.py. Läuft nach hd_campus und
  vor planke_weg und hd_bruecken. Ein zweiter Lauf ändert nichts mehr.
- Lichtpunkte für ext_config.ini: die 33 mit dem Boden versetzten Laternen nachziehen, die neuen anhängen. Teleportziele nur, wenn reichartshausen/teleports.json vorliegt.

  python hd_reichartshausen.py KARTENORDNER ZIEL [ZUSATZMODELLE]    nur geänderte und neue Dateien nach ZIEL
Erzeugt wird alles von reich_netz.py, _bau.py, _unterschied.py, _ausstattung.py und _weg.py."""
import hashlib
import json
import lzma
import pickle
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hd_emmertsgrund import _auftrag, eintragen

ORDNER = Path(__file__).resolve().parent / "reichartshausen"
MODELLE = ("reichartshausen_strassen", "reichartshausen_ausstattung")
LAYOUTS = ("komplett",)


def listen(quelle, ziel=None):
    """Zusatzmodelle in die Modelllisten eintragen (ziel None: an Ort und Stelle)"""
    for l in LAYOUTS:
        p = Path(quelle) / f"models_{l}.ini"
        if p.is_file():
            t = p.read_bytes().decode("utf-8")
            for n in MODELLE:
                t = eintragen(t, n)
            (Path(ziel or quelle) / p.name).write_bytes(t.encode("utf-8"))


MARKE = "; Reichartshausen: Laternen (hd_reichartshausen.py)"


def ext_config(text):
    """Lichter versetzter Laternen nachziehen und die der neuen anhängen, einmalig"""
    if MARKE in text:
        return text
    import hd_lichter
    import lamps
    import numpy as np
    v = json.loads((ORDNER / "versetzt.json").read_text())
    text = hd_lichter.versetzen(text, [(*q["alt"], q["neu"][1]) for q in v], "Reichartshausen")
    alt = hd_lichter.punkte(text)[1]
    # „neu“ enthält auch Laternen, die nur mehr als 30 cm höher oder tiefer stehen: ihr Licht ist oben schon nachgezogen
    p = [q for q in json.loads((ORDNER / "laternen.json").read_text())["neu"] if not len(alt) or np.linalg.norm(alt - q, axis=1).min() > .3]
    nl = "\r\n" if "\r\n" in text else "\n"
    s = f"\n{MARKE}\n[LIGHT_SERIES_...]\nACTIVE = 1\nDESCRIPTION = Strassenlaternen Reichartshausen, {len(p)} Lichter\n{lamps._LIGHT_PARAMS}"
    s += "".join(f"POSITION_{i} = {x:.2f}, {y:.2f}, {z:.2f}\n" for i, (x, y, z) in enumerate(p))
    return text.rstrip() + nl + s.replace("\n", nl)


def teleports(text):
    """Ziel an teleports_csp_extra_options.ini anhängen, einmalig"""
    if not (ORDNER / "teleports.json").is_file():
        return text
    nl = "\r\n" if "\r\n" in text else "\n"
    i = max([-1, *map(int, re.findall(r"(?m)^POINT_(\d+) *=", text))])
    neu = []
    for z in json.loads((ORDNER / "teleports.json").read_text(encoding="utf-8")):
        if f"= {z['name']}" not in text:
            i += 1
            neu += [f"POINT_{i} = {z['name']}", f"POINT_{i}_POS = " + ", ".join(f"{w:.2f}" for w in z["pos"]),
                    f"POINT_{i}_HEADING = {z['heading']}", f"POINT_{i}_GROUP = Orte", ""]
    return text.rstrip() + nl * 2 + nl.join(neu) if neu else text


def anwenden(dst, ordner, modelle=None, procs=4):
    """Geänderte Kopien und Zusatzmodelle nach ORDNER -> {Datei: {Material: (gefunden, gesucht)}}"""
    dst, ordner = Path(dst), Path(ordner)
    if modelle is None:
        from config import BUILD
        modelle = BUILD / "abschluss"
    weg = pickle.loads(lzma.decompress((ORDNER / "weg.pkl.xz").read_bytes()))
    fertig = all((dst / f"{n}.kn5").is_file() for n in MODELLE)
    with ProcessPoolExecutor(procs) as p:
        auf = sorted(((dst / d, ordner, g) for d, g in weg.items() if (dst / d).is_file()), key=lambda a: -a[0].stat().st_size)
        bericht = dict(p.map(_auftrag, auf))
    fehlt = {d: {k: v for k, v in g.items() if v[0] < v[1]} for d, g in bericht.items()}
    fehlt = {d: g for d, g in fehlt.items() if g}
    if fehlt and not fertig:
        raise SystemExit(f"Reichartshausen: nicht gefunden, Stufe neu rechnen: {fehlt}")      # sonst stünde altes und neues doppelt
    summen = json.loads((ORDNER / "zusatz.json").read_text(encoding="utf-8"))
    for n in MODELLE:
        q = Path(modelle) / f"{n}.kn5"
        if hashlib.sha256(q.read_bytes()).hexdigest() != summen[n]:
            raise SystemExit(f"Reichartshausen: {q} passt nicht zu reichartshausen/weg.pkl.xz")
        shutil.copyfile(q, ordner / f"{n}.kn5")
    return bericht


if __name__ == "__main__":
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    b = anwenden(*sys.argv[1:4])
    for d, g in b.items():
        a, n = sum(v[0] for v in g.values()), sum(v[1] for v in g.values())
        print(f"{d}: {a} von {n} Dreiecken ausgeblendet", {k: v for k, v in g.items() if v[0] < v[1]} or "")
    listen(sys.argv[1], sys.argv[2])
    for d, f in (("extension/ext_config.ini", ext_config), ("teleports_csp_extra_options.ini", teleports)):
        z = Path(sys.argv[2]) / d
        if not (Path(sys.argv[1]) / d).is_file():
            continue
        z.parent.mkdir(exist_ok=True)
        z.write_bytes(f((Path(sys.argv[1]) / d).read_bytes().decode("utf-8")).encode("utf-8"))
