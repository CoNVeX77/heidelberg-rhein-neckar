"""Genauigkeitsgrenze der Ost-Stufe 2.

Die AC-Welt rechnet in float32 um ORIGIN (476000/5469000); ab |x| > 32 768 m (E > 508 768) zittert die Darstellung.
Blockspalte 507 reicht bis E 509 000. Straßen werden deshalb an SCHNITT_E gekappt (Fahrbahnrand bleibt westlich
E 508 768): Wege ganz östlich davon fallen weg, kreuzende Wege enden an der Grenze (künstlicher Endknoten, wie
roads.TRIM_ENDS). Gilt nur für die Stufe-2-Zeilen N 5452–5486 und NUR mit AC_OST2=1 (roads.load_roads ruft kappen()
nur dann auf, und nur für die Stufe-2-Wege aus ost2_road_ids.json) – ohne Variable ändert sich nichts.
"""
import numpy as np

from config import ORIGIN_E

GRENZE_E = ORIGIN_E + 32768.0          # 508 768
SCHNITT_E = GRENZE_E - 18.0            # 508 750: Achse endet hier, Fahrbahn + Bankett bleiben innerhalb
N0, N1 = 5452000.0, 5486000.0
# Nördlich N 5486 liegt östlich E 493 kein Kartenblock und kein DGM;
# geo.sample liefert dort das grobe Füllraster (bis +90 m daneben) -> L 2311/B 45/L 3120 stiegen auf den letzten
# 50–120 m bis +37 m über das Gelände. Stufe-2-Wege enden deshalb am Kartenrand (Achse bis SCHNITT_N).
SCHNITT_N = N1 - 2.0
STAT = {}


def _cut(a, b, x):
    f = (x - a[0]) / (b[0] - a[0])
    return a + f * (b - a)


def kappen(roads, ids):
    """Nur Stufe-2-Wege (ids = ost2_road_ids) kappen; bestehende Wege (Altgebiet, Bonfeld, Stufe 1) bleiben unberührt.
    -> neue Liste; STAT: gekappt/weg (id -> (Name, Länge weg m))."""
    out, gek, weg = [], {}, {}
    for r in roads:
        xy = np.asarray(r["xy"], float)
        if r["id"] not in ids or len(xy) < 2 or xy[:, 0].max() <= SCHNITT_E:
            out.append(r)
            continue
        inside_rows = (xy[:, 1] >= N0) & (xy[:, 1] <= N1)
        if not inside_rows.any():
            out.append(r)
            continue
        seg = np.hypot(*np.diff(xy[:, :2], axis=0).T)
        if xy[:, 0].min() > SCHNITT_E:
            weg[r["id"]] = (r.get("ref") or r.get("name") or r["hw"], float(seg.sum()))
            continue
        ok = xy[:, 0] <= SCHNITT_E
        # längster zusammenhängender Lauf innerhalb
        best, cur = (0, 0), None
        for i, v in enumerate(ok):
            if v and cur is None:
                cur = i
            if (not v or i == len(ok) - 1) and cur is not None:
                end = i + 1 if v else i
                if end - cur > best[1] - best[0]:
                    best = (cur, end)
                cur = None
        i0, i1 = best
        nodes = list(r["nodes"])
        pts, nds = list(xy[i0:i1]), nodes[i0:i1]
        if i0 > 0:
            pts.insert(0, _cut(xy[i0 - 1], xy[i0], SCHNITT_E))
            nds.insert(0, -(2 * 10 ** 12) - abs(int(r["id"])))
        if i1 < len(xy):
            pts.append(_cut(xy[i1 - 1], xy[i1], SCHNITT_E))
            nds.append(-(3 * 10 ** 12) - abs(int(r["id"])))
        pts = np.array(pts)
        if len(pts) < 2 or np.hypot(*np.diff(pts[:, :2], axis=0).T).sum() < 2.0:
            weg[r["id"]] = (r.get("ref") or r.get("name") or r["hw"], float(seg.sum()))
            continue
        r = dict(r)
        r["xy"], r["nodes"] = pts, nds
        gek[r["id"]] = (r.get("ref") or r.get("name") or r["hw"], float(seg.sum() - np.hypot(*np.diff(pts[:, :2], axis=0).T).sum()))
        out.append(r)
    STAT["gekappt"], STAT["weg"] = gek, weg
    return _nordrand(out, ids)


def _cutn(a, b, y):
    f = (y - a[1]) / (b[1] - a[1])
    return a + f * (b - a)


def _nordrand(roads, ids):
    """Stufe-2-Wege an SCHNITT_N kappen (nur Wege mit Punkten östlich E 493 000 und nördlich SCHNITT_N)."""
    out, gek, weg = [], {}, {}
    for r in roads:
        xy = np.asarray(r["xy"], float)
        if r["id"] not in ids or len(xy) < 2 or xy[:, 1].max() <= SCHNITT_N or xy[:, 0].max() < 493000.0:
            out.append(r)
            continue
        seg = np.hypot(*np.diff(xy[:, :2], axis=0).T)
        ok = xy[:, 1] <= SCHNITT_N
        if not ok.any():
            weg[r["id"]] = (r.get("ref") or r.get("name") or r["hw"], float(seg.sum()))
            continue
        best, cur = (0, 0), None
        for i, v in enumerate(ok):
            if v and cur is None:
                cur = i
            if (not v or i == len(ok) - 1) and cur is not None:
                end = i + 1 if v else i
                if end - cur > best[1] - best[0]:
                    best = (cur, end)
                cur = None
        i0, i1 = best
        nodes = list(r["nodes"])
        pts, nds = list(xy[i0:i1]), nodes[i0:i1]
        if i0 > 0:
            pts.insert(0, _cutn(xy[i0 - 1], xy[i0], SCHNITT_N))
            nds.insert(0, -(4 * 10 ** 12) - abs(int(r["id"])))
        if i1 < len(xy):
            pts.append(_cutn(xy[i1 - 1], xy[i1], SCHNITT_N))
            nds.append(-(5 * 10 ** 12) - abs(int(r["id"])))
        pts = np.array(pts)
        if len(pts) < 2 or np.hypot(*np.diff(pts[:, :2], axis=0).T).sum() < 2.0:
            weg[r["id"]] = (r.get("ref") or r.get("name") or r["hw"], float(seg.sum()))
            continue
        r = dict(r)
        r["xy"], r["nodes"] = pts, nds
        gek[r["id"]] = (r.get("ref") or r.get("name") or r["hw"], float(seg.sum() - np.hypot(*np.diff(pts[:, :2], axis=0).T).sum()))
        out.append(r)
    STAT["nord_gekappt"], STAT["nord_weg"] = gek, weg
    return out


# östlich SCHNITT_E
# in den Stufe-2-Reihen keine befahrbaren Nebenflächen – Feld-/Waldwege (build._tracks) und befestigte Zusatzflächen
# (build._paved_extra_for). Nachweis Probebau: build/ost2/ost_grenze_nachher.log (0 Dreiecke östlich E 508768).
def _streifen():
    import shapely
    return shapely.box(SCHNITT_E, N0, 600000.0, N1)


def wege_kappen(ws):
    """Feldweg-Dicts (xy) -> Teilstücke westlich SCHNITT_E (Reihen N0–N1); übrige unverändert."""
    import shapely
    st = _streifen()
    out = []
    for w in ws:
        ln = shapely.LineString(np.asarray(w["xy"])[:, :2])
        if not ln.intersects(st):
            out.append(w)
            continue
        for q in shapely.get_parts(ln.difference(st)):
            if q.length > 1.0:
                d = dict(w)
                d["xy"] = [tuple(c) for c in q.coords]
                out.append(d)
    return out


def flaechen_kappen(parts):
    """Polygone -> ohne den Streifen östlich SCHNITT_E."""
    import shapely
    st = _streifen()
    out = []
    for p in parts:
        if p.intersects(st):
            g = shapely.make_valid(p.difference(st))
            out.extend(q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area > 1.0)
        else:
            out.append(p)
    return out
