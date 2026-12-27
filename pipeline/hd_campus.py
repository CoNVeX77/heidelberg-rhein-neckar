"""Klinik Speyererhof, Max-Planck-Institut für Kernphysik und EMBL in einen fertigen Export einsetzen.

- drei Zusatzmodelle: campus_strassen.kn5 (78 Wege, Gehwege, Gelände, Kollision), campus.kn5 (Häuser, Rundbau, Bogenbrücke, befahrbares
  Parkdeck), campus_ausstattung.kn5 (Bäume, Laternen, Parkplatzbelag, Kanaldeckel)
- blendet in den vorhandenen Modellen aus, was sie ersetzen, nur über Indexlisten wie hd_emmertsgrund.py. Läuft nach hd_emmertsgrund
  und vor hd_bruecken. Ein zweiter Lauf ändert nichts mehr.
- Lichtpunkte der neuen Laternen für ext_config.ini, ein Teleportziel

  python hd_campus.py KARTENORDNER ZIEL [ZUSATZMODELLE]    nur geänderte und neue Dateien nach ZIEL
Erzeugt wird alles von campus_netz.py, _bau.py, _unterschied.py, _bauten.py, _ausstattung.py und _weg.py."""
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

ORDNER = Path(__file__).resolve().parent / "campus"
MODELLE = ("campus_strassen", "campus", "campus_ausstattung")
LAYOUTS = ("heidelberg", "komplett")


def listen(quelle, ziel=None):
    """Zusatzmodelle in die Modelllisten eintragen (ziel None: an Ort und Stelle)"""
    for l in LAYOUTS:
        p = Path(quelle) / f"models_{l}.ini"
        if p.is_file():
            t = p.read_bytes().decode("utf-8")
            for n in MODELLE:
                t = eintragen(t, n)
            (Path(ziel or quelle) / p.name).write_bytes(t.encode("utf-8"))


MARKE = "; Campus Speyererhof, Max-Planck-Institut, EMBL: Laternen (hd_campus.py)"


def ext_config(text):
    """Lichtkegel der neuen Laternen anhängen, einmalig"""
    if MARKE in text:
        return text
    import lamps
    p = json.loads((ORDNER / "laternen.json").read_text())["neu"]
    nl = "\r\n" if "\r\n" in text else "\n"
    s = f"\n{MARKE}\n[LIGHT_SERIES_...]\nACTIVE = 1\nDESCRIPTION = Strassenlaternen Campus am Hang, {len(p)} Lichter\n{lamps._LIGHT_PARAMS}"
    s += "".join(f"POSITION_{i} = {x:.2f}, {y:.2f}, {z:.2f}\n" for i, (x, y, z) in enumerate(p))
    return text.rstrip() + nl + s.replace("\n", nl)


def teleports(text):
    """Ziel an teleports_csp_extra_options.ini anhängen, einmalig"""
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
        raise SystemExit(f"Campus: nicht gefunden, Stufe neu rechnen: {fehlt}")      # sonst stünde altes und neues doppelt
    summen = json.loads((ORDNER / "zusatz.json").read_text(encoding="utf-8"))
    for n in MODELLE:
        q = Path(modelle) / f"{n}.kn5"
        if hashlib.sha256(q.read_bytes()).hexdigest() != summen[n]:
            raise SystemExit(f"Campus: {q} passt nicht zu campus/weg.pkl.xz")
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
        z.parent.mkdir(exist_ok=True)
        z.write_bytes(f((Path(sys.argv[1]) / d).read_bytes().decode("utf-8")).encode("utf-8"))
