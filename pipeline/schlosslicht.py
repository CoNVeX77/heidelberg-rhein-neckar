"""Nächtliche Anstrahlung des Heidelberger Schlosses.

Das Schloss ist der 3D-Scan in build/landmarks.kn5 (landmarks.py, Materialien lm_schloss_heidelberg_*).
Vor jede größere Wandfläche des Scans kommt ein warmweißer Strahler am Wandfuß, der schräg nach oben
auf die Wand zielt, wie bei der echten Schlossbeleuchtung. Nur CSP-Abschnitte, kein Blockbau.

    python schlosslicht.py          Wandflächen auswerten -> data/landmarks/schloss_heidelberg_lights.json
                                    + Draufsicht build/schlosslicht/plan.png
make_track.write_ext_config hängt ext_config() an, sobald die JSON-Datei existiert.
Helligkeit und Farbe: Konstanten unten (nach Rückmeldung aus dem Spiel anpassen).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely

from config import BUILD, DATA, ORIGIN_E, ORIGIN_N

NAME = "schloss_heidelberg"
OUT = DATA / "landmarks" / f"{NAME}_lights.json"
BASE_H = 100.0                       # wie landmarks.BASE_H: AC-Höhe = NN-Höhe − 100

# Auswertung
CELL = 18.0                          # m: Rasterzelle für Wandabschnitte
MIN_AREA = 120.0                     # m² Wandfläche je Abschnitt, sonst kein Strahler
MIN_SPAN = 5.0                       # m Wandhöhe
MIN_GAP = 14.0                       # m Mindestabstand zweier Strahler gleicher Richtung

# Licht (CSP)
COLOR = "1, 0.62, 0.30"              # warm wie Natriumdampf (7.12. wärmer, vorher 1, 0.74, 0.46)
INTENSITY = 7.5                      # (16 -> 11.2), dann „noch dunkler und wärmer“ (-> 7.5)
SPOT = 110
SPOT_SHARPNESS = 0.25
FADE_AT = 2500                       # m: von der Altstadt und den Neckarbrücken aus sichtbar
FADE_SMOOTH = 300
# # Nachtprobe: CSP schaltet die Strahler zwischen 1450 und 1500 m Kameraabstand hart ab (FADE_AT hilft nicht), der
# Heiligenberg liegt 1520 m entfernt. Deshalb leuchtet das Scan-Material nachts zusätzlich schwach selbst (ksEmissive,
# wird mit der Textur multipliziert, wirkt in jeder Entfernung; CONDITION NIGHT_SMOOTH -> tagsüber 0).
# Geeicht im Spiel: 0.04 = weiß überstrahlt, 0.0012 zu dunkel, 0.004 passt zur angestrahlten Nahansicht.
# Verworfen: Fernfassung mit LOD-Wechsel (lod_in/lod_out griff im Test nicht) – build/perf/schloss_fern_verworfen.kn5.
FERN_GLUT = 0.004
FERN_FARBE = (255, 170, 95)


def _walls():
    """Wanddreiecke des Schloss-Scans: Mittelpunkt (UTM E, N, NN), Fläche, waagrechte Außennormale."""
    import kn5_read
    _, mats, meshes, _ = kn5_read.read(BUILD / "landmarks.kn5")
    ids = {i for i, m in enumerate(mats) if m["name"].startswith(f"lm_{NAME}_")}
    cen, area, nrm = [], [], []
    for m in meshes:
        if m["mat"] not in ids:
            continue
        v = m["v"][:, :3].astype(np.float64)
        P = np.stack([v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2], v[:, 1] + BASE_H], 1)
        a, b, c = P[m["i"][:, 0]], P[m["i"][:, 1]], P[m["i"][:, 2]]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n, axis=1)
        ok = ln > 1e-9
        n = n[ok] / ln[ok, None]
        cen.append(((a + b + c) / 3)[ok])
        area.append(ln[ok] / 2)
        nrm.append(n)
    cen, area, nrm = np.concatenate(cen), np.concatenate(area), np.concatenate(nrm)
    wall = np.abs(nrm[:, 2]) < 0.35
    cen, area, nrm = cen[wall], area[wall], nrm[wall]
    h = nrm[:, :2] / np.linalg.norm(nrm[:, :2], axis=1)[:, None]
    # Richtung nach außen: 2,5 m vor der Wand darf kein Schlossgrundriss sein (Innenhof zählt als außen)
    fp = shapely.from_wkb((DATA / "landmarks" / f"{NAME}_hide.wkb").read_bytes())
    fp_in = shapely.buffer(fp, -1.0)
    probe = cen[:, :2] + 2.5 * h
    flip = shapely.contains_xy(fp_in, probe[:, 0], probe[:, 1])
    h[flip] *= -1
    return cen, area, h, fp


def analyse():
    from geo import sample
    cen, area, h, fp = _walls()
    print(f"{len(cen)} Wanddreiecke, {area.sum():.0f} m² Wandfläche", flush=True)
    sector = np.round(np.degrees(np.arctan2(h[:, 1], h[:, 0])) / 45.0).astype(int) % 8
    cell = np.floor(cen[:, :2] / CELL).astype(int)
    key = np.stack([sector, cell[:, 0], cell[:, 1]], 1)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    cand = []
    for k in range(len(uk)):
        s = inv == k
        A = area[s].sum()
        if A < MIN_AREA:
            continue
        w = area[s]
        z = cen[s, 2]
        zlo, zhi = np.percentile(z, 5), np.percentile(z, 95)
        if zhi - zlo < MIN_SPAN:
            continue
        c = (cen[s, :2] * w[:, None]).sum(0) / w.sum()
        n = (h[s] * w[:, None]).sum(0)
        n /= np.linalg.norm(n)
        cand.append(dict(c=c, n=n, zlo=float(zlo), zhi=float(zhi), area=float(A), sector=int(uk[k, 0])))
    cand.sort(key=lambda d: -d["area"])
    keep = []
    for d in cand:                                  # dichte Nachbarn gleicher Richtung zusammenfassen
        if any(o["sector"] == d["sector"] and np.linalg.norm(o["c"] - d["c"]) < MIN_GAP for o in keep):
            continue
        keep.append(d)
    lights = []
    for d in keep:
        span = d["zhi"] - d["zlo"]
        dist = float(np.clip(0.7 * span, 8.0, 22.0))
        while dist > 3.0:                           # Strahler nicht in ein anderes Schlossgebäude stellen
            p = d["c"] + dist * d["n"]
            if not shapely.contains_xy(fp, p[0], p[1]):
                break
            dist -= 2.0
        p = d["c"] + dist * d["n"]
        if shapely.contains_xy(fp, p[0], p[1]):      # kein Platz vor der Wand (Innenwände, Dachaufbauten)
            continue
        ground = float(sample(np.array([p[0]]), np.array([p[1]]))[0])
        pz = max(ground + 0.6, d["zlo"] - 6.0)      # am Boden; fällt der Hang steil ab, höchstens 6 m unter dem Wandfuß
        target = np.array([d["c"][0], d["c"][1], d["zlo"] + 0.55 * span])
        pos = np.array([p[0], p[1], pz])
        v = target - pos
        rng = float(np.hypot(np.linalg.norm(v[:2]), d["zhi"] - pz) * 1.35 + 5)
        lights.append(dict(e=round(float(pos[0]), 2), n=round(float(pos[1]), 2), h=round(float(pos[2]), 2),
                           dir=[round(float(x), 4) for x in v / np.linalg.norm(v)], range=round(rng, 1),
                           wall_area=round(d["area"]), wall_span=round(span, 1)))
    OUT.write_text(json.dumps(lights, indent=1), encoding="utf-8")
    print(f"{len(lights)} Strahler -> {OUT}")
    _plan(fp, lights)
    return lights


def _plan(fp, lights):
    from PIL import Image, ImageDraw
    d = BUILD / "schlosslicht"
    d.mkdir(exist_ok=True)
    x0, y0, x1, y1 = fp.bounds
    x0, y0, x1, y1 = x0 - 30, y0 - 30, x1 + 30, y1 + 30
    s = 1000 / max(x1 - x0, y1 - y0)
    im = Image.new("RGB", (int((x1 - x0) * s), int((y1 - y0) * s)), "#1e2230")
    dr = ImageDraw.Draw(im)
    px = lambda e, n: ((e - x0) * s, (y1 - n) * s)
    for g in getattr(fp, "geoms", [fp]):
        dr.polygon([px(*c) for c in g.exterior.coords], fill="#a8785c", outline="#e0c0a0")
        for r in g.interiors:
            dr.polygon([px(*c) for c in r.coords], fill="#1e2230", outline="#e0c0a0")
    for L in lights:
        a = px(L["e"], L["n"])
        b = px(L["e"] + L["dir"][0] * 10, L["n"] + L["dir"][1] * 10)
        dr.line([a, b], fill="#ffcc66", width=2)
        dr.ellipse([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], fill="#ffaa33")
    dr.text((8, 8), f"Schlossbeleuchtung: {len(lights)} Strahler (Norden oben, Pfeil = 10 m)", fill="white")
    im.save(d / "plan.png")
    print("Draufsicht ->", d / "plan.png")


def _fern_mats():
    """Namen der Scan-Materialien (CSP kennt in MATERIALS keinen Platzhalter „?“)."""
    import kn5_read
    return ", ".join(m["name"] for m in kn5_read.read(BUILD / "landmarks.kn5")[1] if m["name"].startswith(f"lm_{NAME}_"))


def ext_config():
    """CSP-Abschnitte (ein [LIGHT_...] je Strahler) für make_track.write_ext_config."""
    if not OUT.exists():
        return ""
    lights = json.loads(OUT.read_text(encoding="utf-8"))
    out = []
    for i, L in enumerate(lights):
        x, y, z = L["e"] - ORIGIN_E, L["h"] - BASE_H, -(L["n"] - ORIGIN_N)
        de, dn, dh = L["dir"]
        out.append(f"""
[LIGHT_...]
; Schlossbeleuchtung (schlosslicht.py); Abschnitt MUSS auf _... oder eine Zahl enden
ACTIVE = 1
DESCRIPTION = Schloss Heidelberg Strahler {i + 1}
POSITION = {x:.2f}, {y:.2f}, {z:.2f}
DIRECTION = {de:.4f}, {dh:.4f}, {-dn:.4f}
SPOT = {SPOT}
SPOT_SHARPNESS = {SPOT_SHARPNESS}
RANGE = {L["range"]}
RANGE_GRADIENT_OFFSET = 0.3
FADE_AT = {FADE_AT}
FADE_SMOOTH = {FADE_SMOOTH}
COLOR = {COLOR}, {INTENSITY}
COLOR_OFF = 0
CONDITION = NIGHT_SMOOTH
""")
    if FERN_GLUT > 0:
        out.append(f"""
[MATERIAL_ADJUSTMENT_...]
ACTIVE = 1
DESCRIPTION = Schloss Heidelberg Eigenleuchten nachts (Fernsicht)
MATERIALS = {_fern_mats()}
KEY_0 = ksEmissive
VALUE_0 = {FERN_FARBE[0]}, {FERN_FARBE[1]}, {FERN_FARBE[2]}, {FERN_GLUT}
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH
""")
    return "".join(out)


if __name__ == "__main__":
    analyse()
    if "-v" in sys.argv:
        print(ext_config()[:1500])
