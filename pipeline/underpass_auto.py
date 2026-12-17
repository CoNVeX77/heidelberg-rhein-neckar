"""Unterführungen, an denen der Damm am Brückenende die untere Fahrbahn überlappt.

Verallgemeinert den Einzelfix `underpass_surface.py` (A 6/L 599, A 5/Roter Straße): Die OSM-Brücke ist oft
kürzer als die lichte Weite, die die untere Straße braucht. Dann liegt der Damm der oberen Straße im Grundriss auf dem
Rand der unteren Fahrbahn; `make_road_z` erzeugt dort eine steile Kante (-> `1WALL_level` statt Asphalt).

  python underpass_auto.py scan     sucht Kandidaten (Geometrie), misst die untere Fahrbahn im INSTALLIERTEN Stand und
                                    trägt die Wege mit Fehlproben ein -> data/underpass_auto.json (Abschnitte,
                                    Plattenlänge je Brücke, neu zu bauende Blöcke); bisherige Einträge bleiben
  python underpass_auto.py messen [Ordner]   nur messen (z. B. build/kn5 vor der Installation)
Beim Blockbau (build.py):
  lower_road(cand, road_z)          hält die Fläche im Abschnitt auf dem Profil der unteren Straße (nur nach unten)
  pavement_edges(cand, tile)        Fahrbahnrand der unteren Straße als Triangulationskante
  slab_length(bridge_id)            Länge der Übergangsplatte dieser Brücke (trägt die obere Fahrbahn über dem Abschnitt)
  keep_road(cand, road_z)           umgekehrter Fall: Fahrbahn NEBEN einer absteigenden Tiefgaragen-/Tunnelrampe bleibt
                                    im Abschnitt auf ihrem eigenen Profil (nur nach oben; Liste "keep" in der Datei,
                                    gefunden mit dem Rampen-Scan: B 3 Sofienstraße, Friedrich-Ebert-Platz, Poststraße)
"""
import json
import sys

import numpy as np
import shapely
from shapely.ops import substring

from config import DATA

FILE = DATA / "underpass_auto.json"
DZ_MIN = 2.5          # m: ab diesem Höhenunterschied gelten zwei Fahrbahnen als verschiedene Ebenen (roads.LEVEL_TOL = 2,0)
PAD = 2.0             # m neben dem unteren Fahrbahnrand, über die die Fläche angeglichen wird
RANGE_PAD = 12.0      # m vor/hinter der Überlappung entlang der unteren Straße
TAPER = 8.0           # m Auslauf der Wirkung an den Abschnittsenden
SLAB_MAX = 16.0
BAD_MIN = 1           # ab so vielen Fehlproben wird ein Weg eingetragen
DRIVE = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
         "tertiary", "tertiary_link", "unclassified", "residential", "living_street"}
SKIP_LOWER = {1091372751, 1057422303}      # schon in underpass_surface.py behandelt

_cfg = None


def _load():
    global _cfg
    if _cfg is None:
        _cfg = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {"lower": {}, "slab": {}, "blocks": []}
        _cfg["lower"] = {int(k): v for k, v in _cfg["lower"].items()}
        _cfg["slab"] = {int(k): float(v) for k, v in _cfg["slab"].items()}
        _cfg["keep"] = {int(k): v for k, v in _cfg.get("keep", {}).items()}
    return _cfg


def slab_length(bridge_id, default=3.0):
    return max(default, _load()["slab"].get(int(bridge_id), default))


KEEP_PAD = 0.5        # m neben dem Fahrbahnrand: Stützkante zur Rampe (steile Dreiecke -> 1WALL_level)
KEEP_TAPER = 6.0      # m Auslauf an den Abschnittsenden


def _records(candidates, which="lower"):
    from roads import road_profile
    low = _load()[which]
    out = []
    for r in candidates:
        if r["id"] not in low:
            continue
        axis, z = road_profile(r)
        line = shapely.LineString(axis)
        st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(axis, axis=0), axis=1))]
        for s0, s1 in low[r["id"]]:
            out.append((line, st, z, r["w"] / 2, float(s0), float(s1)))
    return out


def keep_road(candidates, original):
    recs = _records(candidates, "keep")
    if not recs:
        return original

    def surface(x, y):
        out = original(x, y)
        for line, st, height, half, s0, s1 in recs:
            part = substring(line, max(0.0, s0 - KEEP_TAPER), min(line.length, s1 + KEEP_TAPER))
            if part.geom_type != "LineString":
                continue
            x0, y0, x1, y1 = part.bounds
            pad = half + KEEP_PAD
            idx = np.flatnonzero((x > x0 - pad) & (x < x1 + pad) & (y > y0 - pad) & (y < y1 + pad))
            if not len(idx):
                continue
            pts = shapely.points(x[idx], y[idx])
            dist = shapely.distance(pts, line)
            s = shapely.line_locate_point(line, pts)
            along = np.clip(np.minimum(s - (s0 - KEEP_TAPER), (s1 + KEEP_TAPER) - s) / KEEP_TAPER, 0, 1)
            weight = np.clip((pad - dist) / KEEP_PAD, 0, 1) * along
            level = np.interp(s, st, height)
            out[idx] += weight * np.maximum(level - out[idx], 0)
        return out
    return surface


def pavement_edges(candidates, tile):
    edges = []
    jobs = [(rec, (0.25,)) for rec in _records(candidates)]
    jobs += [(rec, (0.0, KEEP_PAD)) for rec in _records(candidates, "keep")]     # Ober- und Unterkante der Stützkante
    for (line, st, z, half, s0, s1), offs in jobs:
        part = substring(line, max(0.0, s0), min(line.length, s1))
        if part.geom_type != "LineString" or part.length < 1:
            continue
        for off in offs:
            b = part.buffer(half + off, cap_style="flat").boundary.intersection(tile)
            if not b.is_empty:
                edges.append(shapely.set_precision(b, 0.01))
    return edges


def lower_road(candidates, original):
    recs = _records(candidates)
    if not recs:
        return original

    def surface(x, y):
        out = original(x, y)
        for line, st, height, half, s0, s1 in recs:
            part = substring(line, max(0.0, s0 - TAPER), min(line.length, s1 + TAPER))
            if part.geom_type != "LineString":
                continue
            x0, y0, x1, y1 = part.bounds
            pad = half + PAD
            idx = np.flatnonzero((x > x0 - pad) & (x < x1 + pad) & (y > y0 - pad) & (y < y1 + pad))
            if not len(idx):
                continue
            pts = shapely.points(x[idx], y[idx])
            dist = shapely.distance(pts, line)
            s = shapely.line_locate_point(line, pts)
            along = np.clip(np.minimum(s - (s0 - TAPER), (s1 + TAPER) - s) / TAPER, 0, 1)
            weight = np.clip((pad - dist) / (PAD - 0.3), 0, 1) * along
            level = np.interp(s, st, height)
            out[idx] -= weight * np.maximum(out[idx] - level, 0)
        return out
    return surface


# ------------------------------------------------------------------ Suche
def _installed_road(src):
    """-> Funktion (e, n) -> Höhen aller 1ROAD/1PIT-Flächen der Blöcke in src unter dem Punkt (m ü. NN).
    Blöcke, die in src fehlen (Probebau mit wenigen Blöcken), kommen aus dem Track-Ordner."""
    import re
    from pathlib import Path
    import kn5_read
    from config import AC_ROOT, ORIGIN_E, ORIGIN_N, TRACK_NAME
    cache = {}
    track = Path(AC_ROOT) / "content" / "tracks" / TRACK_NAME

    def at(e, n):
        ke, kn = int(e // 1000), int(n // 1000)
        k = (ke - (0 if ke % 2 else 1), kn - (kn % 2))
        if k not in cache:
            f = src / f"block_{k[0]}_{k[1]}.kn5"
            if not f.exists():
                f = track / f.name
            T = [m["v"][:, :3][m["i"]] for m in kn5_read.read(f)[2] if re.match(r"\d+(ROAD|PIT)", m["name"])] if f.exists() else []
            cache[k] = np.vstack(T) if T else np.zeros((0, 3, 3), np.float32)
        T = cache[k]
        x, zc = e - ORIGIN_E, -(n - ORIGIN_N)
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        bb = ((np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0]) <= x) & (np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0]) >= x) &
              (np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2]) <= zc) & (np.maximum(np.maximum(a[:, 2], b[:, 2]), c[:, 2]) >= zc))
        a, b, c = a[bb], b[bb], c[bb]
        if not len(a):
            return np.zeros(0)
        v0, v1, v2 = b[:, [0, 2]] - a[:, [0, 2]], c[:, [0, 2]] - a[:, [0, 2]], np.array([x, zc]) - a[:, [0, 2]]
        d = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        ok = np.abs(d) > 1e-9
        d = np.where(ok, d, 1)
        u = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / d
        w = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / d
        hit = ok & (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
        return a[hit, 1] + u[hit] * (b[hit, 1] - a[hit, 1]) + w[hit] * (c[hit, 1] - a[hit, 1]) + 100
    return at


def scan(src=None, apply=True):
    """Sucht Kandidaten (Geometrie) und misst die untere Fahrbahn im Blockstand `src` (Standard: Track-Ordner).
    apply=True: Wege mit Fehlproben kommen in die Datei (bisherige bleiben erhalten). apply=False: nur messen."""
    import ai_network
    import bridges
    import chains
    from pathlib import Path
    from config import AC_ROOT, TRACK_NAME
    from roads import load_roads
    src = Path(src) if src else Path(AC_ROOT) / "content" / "tracks" / TRACK_NAME
    allr = load_roads()
    bridges.init_ground_ends(allr)
    chains.build(allr, use_cache=True)
    R = [r for r in allr if r["hw"] in DRIVE and not r.get("tunnel")]
    B = [r for r in R if r.get("bridge")]
    tree = shapely.STRtree([r["line"] for r in R])
    btree = shapely.STRtree([r["line"] for r in B])
    prof = {}

    def pz(r, s):
        if r["id"] not in prof:
            _, st, z = ai_network.profile_z(r)
            prof[r["id"]] = (st, z)
        return float(np.interp(s, *prof[r["id"]]))

    def touching_bridges(q):
        """Brücken, die an einem Ende von q anschließen -> [(Brücke, Station des Anschlusses auf q)]"""
        res = []
        for s_end, pt in ((0.0, q["line"].coords[0]), (q["line"].length, q["line"].coords[-1])):
            p = shapely.Point(pt)
            for j in btree.query(p.buffer(0.3)):
                b = B[j]
                ends = (shapely.Point(b["line"].coords[0]), shapely.Point(b["line"].coords[-1]))
                if b is not q and min(p.distance(ends[0]), p.distance(ends[1])) < 0.3:
                    res.append((b, s_end))
        return res

    def slab_need(q, s_end, r):
        """Wie weit ab dem Brückenende liegt die obere Fahrbahn (volle Breite) im Angleichbereich der unteren Straße?"""
        need = 0.0
        for t in np.arange(0.0, min(40.0, q["line"].length) + 0.01, 1.0):
            u = q["line"].interpolate(t if s_end == 0.0 else q["line"].length - t)
            if u.distance(r["line"]) < r["w"] / 2 + PAD + q["w"] / 2:
                need = t
        return need + 1.5

    at = _installed_road(src)
    low_known = _load()["lower"]
    cand = {}
    for r in R:
        if r.get("bridge") or r["id"] in SKIP_LOWER:
            continue
        hits = []
        L = r["line"].length
        for s in np.arange(0.5, L, 2.0):
            p = r["line"].interpolate(s)
            zr = pz(r, s)
            for j in tree.query(p.buffer(r["w"] / 2 + PAD + 8)):
                q = R[j]
                if q is r or q.get("bridge"):
                    continue
                if q["line"].distance(p) > r["w"] / 2 + PAD + q["w"] / 2:
                    continue
                sq = q["line"].project(p)
                if pz(q, sq) - zr < DZ_MIN:
                    continue
                for b, s_end in touching_bridges(q):
                    if b["line"].distance(r["line"]) < 0.5 and abs(sq - s_end) < 40:      # Brücke kreuzt die untere Straße
                        hits.append((s, q, b, s_end, p))
        if not hits:
            continue
        ss = np.sort(np.array([h[0] for h in hits]))
        runs, cur = [], [ss[0], ss[0]]
        for v in ss[1:]:
            if v - cur[1] > 15:
                runs.append(cur)
                cur = [v, v]
            cur[1] = v
        runs.append(cur)
        slabs = {}
        for s, q, b, s_end, p in hits:
            key = (q["id"], b["id"], s_end)
            if key not in slabs:
                slabs[key] = slab_need(q, s_end, r)
        per_bridge = {}
        for (qid, bid, s_end), v in slabs.items():
            per_bridge[bid] = round(float(min(SLAB_MAX, max(per_bridge.get(bid, 3.0), v))), 1)
        # Messung im Blockstand: quer über die untere Fahrbahn
        half, n_all, n_bad = r["w"] / 2, 0, 0
        for a, b_ in runs:
            for s in np.arange(max(0.5, a - 4), min(L - 0.5, b_ + 4) + 0.01, 1.0):
                p0 = np.array(r["line"].interpolate(s).coords[0])
                p1 = np.array(r["line"].interpolate(min(s + 0.5, L)).coords[0])
                t = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
                nrm = np.array([-t[1], t[0]])
                zr = pz(r, s)
                for f in (-0.85, -0.5, 0.0, 0.5, 0.85):
                    h = at(*(p0 + nrm * half * f))
                    n_all += 1
                    n_bad += int(not len(h) or np.min(np.abs(h - zr)) > 0.35)
        blocks = set()
        for s, q, b, s_end, p in hits:
            for dx in (-60, 60):
                for dy in (-60, 60):
                    ke, kn = int((p.x + dx) // 1000), int((p.y + dy) // 1000)
                    blocks.add((ke - (0 if ke % 2 else 1), kn - (kn % 2)))
        cand[r["id"]] = dict(hw=r["hw"], name=str(r.get("ref") or r.get("name") or ""), e=round(hits[0][4].x), n=round(hits[0][4].y),
                             ranges=[[round(float(max(0.0, a - RANGE_PAD)), 1), round(float(min(L, b_ + RANGE_PAD)), 1)] for a, b_ in runs],
                             slab=per_bridge, blocks=sorted(blocks), bad=n_bad, samples=n_all)
    # obere Fahrbahn: Zufahrt ab jedem Brückenende der eingetragenen Brücken, 30 m weit, quer über die Breite
    up_all = up_bad = 0
    up_rows = []
    slab_ids = set(_load()["slab"]) | {b for v in cand.values() if v["bad"] >= BAD_MIN for b in v["slab"]}
    for b in B:
        if b["id"] not in slab_ids:
            continue
        for end in (b["line"].coords[0], b["line"].coords[-1]):
            pe = shapely.Point(end)
            for j in tree.query(pe.buffer(0.3)):
                q = R[j]
                if q is b or q.get("bridge"):
                    continue
                d0, d1 = pe.distance(shapely.Point(q["line"].coords[0])), pe.distance(shapely.Point(q["line"].coords[-1]))
                if min(d0, d1) > 0.3:
                    continue
                Lq, half, nb = q["line"].length, q["w"] / 2, 0
                for t in np.arange(0.5, min(30.0, Lq - 0.5), 1.0):
                    sq = t if d0 < d1 else Lq - t
                    p0 = np.array(q["line"].interpolate(sq).coords[0])
                    p1 = np.array(q["line"].interpolate(min(sq + 0.5, Lq)).coords[0])
                    tt = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
                    nrm = np.array([-tt[1], tt[0]])
                    zq = pz(q, sq)
                    for f in (-0.8, -0.4, 0.0, 0.4, 0.8):
                        h = at(*(p0 + nrm * half * f))
                        up_all += 1
                        miss = not len(h) or np.min(np.abs(h - zq)) > 0.35
                        up_bad += int(miss)
                        nb += int(miss)
                if nb:
                    up_rows.append((nb, q["id"], q["hw"], str(q.get("ref") or q.get("name") or ""), round(end[0]), round(end[1]), b["id"]))
    print(f"obere Zufahrten an {len(slab_ids)} Brücken: {up_bad} Fehlproben von {up_all}")
    for row in sorted(up_rows, reverse=True)[:25]:
        print(f"   oben {row[0]:3d} Weg {row[1]} {row[2]:14s} {row[3][:20]:20s} Brückenende E{row[4]} N{row[5]} (Brücke {row[6]})")
    bad = {k: v for k, v in cand.items() if v["bad"] >= BAD_MIN}
    print(f"{len(cand)} Kandidaten, {len(bad)} mit Fehlproben (>= {BAD_MIN}) im Stand {src}; Fehlproben gesamt "
          f"{sum(v['bad'] for v in cand.values())} von {sum(v['samples'] for v in cand.values())}")
    for k, v in sorted(cand.items(), key=lambda kv: -kv[1]["bad"]):
        if v["bad"]:
            mark = "*" if k in low_known else " "
            print(f" {mark}{v['bad']:3d}/{v['samples']:4d} Weg {k} {v['hw']:14s} {v['name'][:22]:22s} E{v['e']} N{v['n']} "
                  f"Abschnitt {v['ranges']} Platten {v['slab']}")
    if not apply:
        return cand
    old = _load()
    lower = dict(old["lower"])
    slab = dict(old["slab"])
    blocks = set()
    for k, v in bad.items():
        lower[k] = v["ranges"]
        for bid, ln in v["slab"].items():
            slab[bid] = max(slab.get(bid, 3.0), ln)
        blocks |= {tuple(b) for b in v["blocks"]}
    FILE.write_text(json.dumps({"lower": lower, "slab": slab, "keep": old.get("keep", {}), "blocks": sorted(blocks)}, indent=1),
                    encoding="utf-8")
    print(f"-> {FILE}: {len(lower)} untere Wege, {len(slab)} Brücken mit Platte, neu zu bauen: "
          + " ".join(f"{e}_{n}" for e, n in sorted(blocks)))
    return cand


if __name__ == "__main__":
    if sys.argv[1:2] == ["scan"]:                      # python underpass_auto.py scan [Ordner mit block_*.kn5]
        scan(sys.argv[2] if len(sys.argv) > 2 else None)
    elif sys.argv[1:2] == ["messen"]:                    # python underpass_auto.py messen [Ordner mit block_*.kn5]
        scan(sys.argv[2] if len(sys.argv) > 2 else None, apply=False)
    else:
        print(__doc__)
