"""Gemeinsame Texturen nur einmal statt in jedem Block.

-> „Texturen teilen testen“.
Befund: Jeder der 347 Blöcke bringt dieselben Fassaden-, Dach-, Asphalt- usw. Texturen mit (445 Namen, gleicher Name =
gleicher Inhalt in allen Blöcken): 3,04 GB Kopien, davon 255 MB verschieden.
Hier: in den Block-KN5 des Streckenordners werden diese Texturen durch 4×4-Platzhalter ersetzt (Rest der Datei bleibt
byte-gleich), die echten Texturen liegen einmal in extension/geteilt/, und CSP setzt sie per [SHADER_REPLACEMENT_...]
RESOURCE_FILE je Material wieder ein (wie fenster.py beim Fensterlicht). Luftbilder (dop_*) bleiben im Block.
Ohne CSP sähe man nur die Platzhalter (grau) – die Strecke setzt CSP ohnehin voraus.

    make_track.py: cache_many() hinter kn5_detailknoten (build/kn5_geteilt), installieren() -> extension/geteilt/
    python textur_teilen.py ORDNER            (Test) Blöcke im Streckenordner umschreiben + extension/geteilt/ + Abschnitt
                                              -> ORDNER/extension/geteilt.ini (make_track hängt ihn an ext_config.ini)
    python textur_teilen.py ORDNER --probe    nur zählen
"""
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

GROESSE_MIN = 16 * 1024          # kleinere Texturen lohnen nicht
UNTERORDNER = "geteilt"


def _platzhalter():
    import numpy as np
    from PIL import Image
    import dds
    return dds.dds_bc1(Image.fromarray(np.full((4, 4, 3), 128, np.uint8)))


def teile(src, dst=None, behalten=("dop",)):
    """Block umschreiben. -> (alte Größe, neue Größe, {Texturname: Bytes}, {Material: {Slot: Texturname}})."""
    b = Path(src).read_bytes()
    o = 6
    assert b[:6] == b"sc6969"
    ver = struct.unpack_from("<I", b, o)[0]
    o += 4 + (4 if ver > 5 else 0)
    kopf = b[:o]
    n = struct.unpack_from("<i", b, o)[0]
    o += 4
    neu, geteilt, platz = [], {}, None
    for _ in range(n):
        aktiv = struct.unpack_from("<i", b, o)[0]
        ln = struct.unpack_from("<I", b, o + 4)[0]
        name = b[o + 8:o + 8 + ln].decode("utf-8")
        o += 8 + ln
        sz = struct.unpack_from("<I", b, o)[0]
        daten = b[o + 4:o + 4 + sz]
        o += 4 + sz
        if sz >= GROESSE_MIN and not name.startswith(behalten):
            geteilt[name] = daten
            platz = platz or _platzhalter()
            daten = platz
        nb = name.encode("utf-8")
        neu.append(struct.pack("<iI", aktiv, len(nb)) + nb + struct.pack("<I", len(daten)) + daten)
    rest = b[o:]
    # Materialien: Name -> {Slot: Texturname} (nur für den ext_config-Abschnitt)
    mats = {}
    r = o
    nm = struct.unpack_from("<i", b, r)[0]
    r += 4

    def s(r):
        ln = struct.unpack_from("<I", b, r)[0]
        return b[r + 4:r + 4 + ln].decode("utf-8"), r + 4 + ln
    for _ in range(nm):
        name, r = s(r)
        _, r = s(r)
        r += 2 + (4 if ver > 4 else 0)
        npr = struct.unpack_from("<I", b, r)[0]
        r += 4
        for _ in range(npr):
            _, r = s(r)
            r += 40
        nt = struct.unpack_from("<I", b, r)[0]
        r += 4
        sl = {}
        for _ in range(nt):
            slot, r = s(r)
            r += 4
            tn, r = s(r)
            if tn in geteilt:
                sl[slot] = tn
        if sl:
            mats[name] = sl
    ausgabe = kopf + struct.pack("<i", n) + b"".join(neu) + rest
    if dst is not None:
        Path(dst).write_bytes(ausgabe)
    return len(b), len(ausgabe), geteilt, mats


def _job(a):
    p, probe = a
    alt, neu, geteilt, mats = teile(p, None if probe else p)
    return p.name, alt, neu, geteilt if not probe else {k: len(v) for k, v in geteilt.items()}, mats


def ext_config(mats):
    """Ein Abschnitt je (Slot, Textur) mit allen Materialien, die sie benutzen."""
    gruppen = {}
    for m, sl in sorted(mats.items()):
        gruppen.setdefault(tuple(sorted(sl.items())), []).append(m)
    cfg = "\n; gemeinsame Texturen einmal in extension/geteilt/ statt in jedem Block (textur_teilen.py)\n"
    for sl, ms in sorted(gruppen.items()):
        for i in range(0, len(ms), 60):
            cfg += f"\n[SHADER_REPLACEMENT_...]\nMATERIALS = {', '.join(ms[i:i + 60])}\n"
            for j, (slot, tn) in enumerate(sl):
                cfg += f"RESOURCE_{j} = {slot}\nRESOURCE_FILE_{j} = {UNTERORDNER}/{tn}\n"
    return cfg


def _cache_job(a):
    import json
    src, out = a
    _, _, geteilt, mats = teile(src, out)
    d = out.parent / UNTERORDNER
    for k, v in geteilt.items():
        if not (d / k).exists() or (d / k).stat().st_size != len(v) or (d / k).read_bytes() != v:
            (d / k).write_bytes(v)        # auch bei gleicher Größe (Farbänderung, zaeune.py)
    out.with_suffix(".json").write_text(json.dumps(mats), encoding="utf-8")
    return src


def cache_many(paths, outdir):
    """make_track-Stufe: Blöcke -> outdir/NAME (Platzhalter), outdir/geteilt/*.dds, outdir/NAME.json (Materialien).
    Nur neu, wenn die Quelle jünger ist. -> {Quelle: Ausgabe}"""
    outdir = Path(outdir)
    (outdir / UNTERORDNER).mkdir(parents=True, exist_ok=True)
    res = {Path(p): outdir / Path(p).name for p in paths}
    todo = [(p, o) for p, o in res.items()
            if not o.exists() or not o.with_suffix(".json").exists() or o.stat().st_mtime < p.stat().st_mtime]
    if todo:
        print(f"Texturen teilen: {len(todo)} von {len(res)} Blöcken", flush=True)
        with ProcessPoolExecutor(8) as ex:
            list(ex.map(_cache_job, todo, chunksize=2))
    return res


def installieren(outdir, bloecke, ext):
    """geteilte Texturen nach ext/geteilt/ abgleichen, -> ext_config-Abschnitt für die genannten Blöcke."""
    import json
    import shutil
    import hd_asphalt
    import hd_export
    outdir, ext = Path(outdir), Path(ext)
    mats = {}
    for b in bloecke:
        mats.update(json.loads((outdir / Path(b).name).with_suffix(".json").read_text(encoding="utf-8")))
    noetig = {tn for sl in mats.values() for tn in sl.values()}
    z = ext / UNTERORDNER
    z.mkdir(parents=True, exist_ok=True)
    for f in z.iterdir():
        if f.name not in noetig:
            f.unlink()
    for tn in noetig:
        q = outdir / UNTERORDNER / tn
        if not (z / tn).exists() or (z / tn).stat().st_size != q.stat().st_size or (z / tn).read_bytes() != q.read_bytes():
            hd_export.copy(q, z / tn)
    if hd_asphalt.NAME in noetig:                                # Vorlage ist schief und zu stark
        hd_asphalt.anwenden(outdir / UNTERORDNER / hd_asphalt.NAME, z / hd_asphalt.NAME)
    return ext_config(mats)


def main(ordner, probe=False):
    ordner = Path(ordner)
    bl = sorted(ordner.glob("block_*_*.kn5"))
    alle, mats, alt, neu = {}, {}, 0, 0
    with ProcessPoolExecutor(8) as ex:
        for name, a, n, g, m in ex.map(_job, [(p, probe) for p in bl], chunksize=2):
            alt, neu = alt + a, neu + n
            for k, v in g.items():
                alle.setdefault(k, v)
            for k, v in m.items():
                assert mats.setdefault(k, v) == v, f"Material {k} uneinheitlich"
    gt = sum(len(v) if isinstance(v, bytes) else v for v in alle.values())
    print(f"{len(bl)} Blöcke: {alt / 1e9:.2f} GB -> {neu / 1e9:.2f} GB, geteilt {len(alle)} Texturen {gt / 1e6:.0f} MB, "
          f"{len(mats)} Materialien")
    if probe:
        return
    d = ordner / "extension" / UNTERORDNER
    d.mkdir(parents=True, exist_ok=True)
    for k, v in alle.items():
        (d / k).write_bytes(v)
    (ordner / "extension" / "geteilt.ini").write_text(ext_config(mats), encoding="utf-8")
    print("->", d, "und extension/geteilt.ini")


if __name__ == "__main__":
    main(sys.argv[1], "--probe" in sys.argv)
