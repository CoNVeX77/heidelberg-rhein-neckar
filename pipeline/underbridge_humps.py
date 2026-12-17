"""Buckel im Straßenprofil unter Brücken.

Das Geländemodell enthält unter breiten Brücken (Bahnanlagen, Hochstraßen) oft das Bauwerk selbst. Die ebenerdige
Straße darunter bekommt dann einen Buckel (Hafenbahnstraße Mannheim: +2,7 m, lichte Höhe nur noch 1,2 m; Neckarstaden
unter der Theodor-Heuss-Brücke hatte denselben Fehler).

  python underbridge_humps.py          sucht Buckel (nur lesend) -> build/buckel_unter_bruecken.json
  python underbridge_humps.py write    trägt sie zusätzlich in data/underbridge_humps.json ein (bisherige bleiben)
Beim Profil (roads._local_profile_corrections):
  apply(key, xy, z)                    glättet den eingetragenen Abschnitt auf die Verbindungslinie seiner Enden
"""
import json
import sys

import numpy as np
import shapely

from config import BUILD, DATA

FILE = DATA / "underbridge_humps.json"
WIN = 45.0            # m vor/hinter der Kreuzung: dort wird die Bezugslinie angesetzt
HUMP_MIN = 0.6        # m über der Bezugslinie
EDGE = 12.0           # m weicher Übergang an den Abschnittsenden
DRIVE = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
         "tertiary", "tertiary_link", "unclassified", "residential", "living_street"}

_cfg = None


def _load():
    global _cfg
    if _cfg is None:
        _cfg = {int(k): v for k, v in json.loads(FILE.read_text(encoding="utf-8")).items()} if FILE.exists() else {}
    return _cfg


def has(key):
    return key in _load()


def apply(key, xy, z):
    """Je Abschnitt [s0, s1]: Profil -> Gerade zwischen z(s0) und z(s1), nur wo das Profil darüber liegt (Buckel)."""
    z = np.asarray(z, float).copy()
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    for s0, s1 in _load()[key]:
        s0, s1 = max(0.0, s0), min(float(s[-1]), s1)
        if s1 - s0 < 4:
            continue
        base = np.interp(s, [s0, s1], np.interp([s0, s1], s, z))
        edge = np.clip(np.minimum(s - s0, s1 - s) / EDGE, 0, 1)
        w = edge * edge * (3 - 2 * edge)
        z = np.where((s > s0) & (s < s1), z - w * np.maximum(z - base, 0), z)
    return xy, z


def scan(write=False):
    import ai_network
    import build
    build._init_worker()
    ctx = build.RAILCTX
    allr = ctx["roads"]
    rails = [r for r in ctx["rails"] if r.get("bridge") and not r.get("tunnel")]
    over = [r for r in allr if r.get("bridge") and r["hw"] in DRIVE | {"service"}] + rails
    otree = shapely.STRtree([o["line"] for o in over])
    found, rows = {}, []
    for r in allr:
        if r["hw"] not in DRIVE or r.get("bridge") or r.get("tunnel"):
            continue
        hits = otree.query(r["line"], predicate="intersects")
        if not len(hits):
            continue
        _, st, z = ai_network.profile_z(r)
        L = float(st[-1])
        if L < 20:
            continue
        cross = []
        for j in hits:
            x = r["line"].intersection(over[j]["line"])
            for pt in (x.geoms if hasattr(x, "geoms") else [x]):
                cross.append(r["line"].project(pt if pt.geom_type == "Point" else pt.centroid))
        cross.sort()
        groups, cur = [], [cross[0], cross[0]]
        for c in cross[1:]:
            if c - cur[1] > 30:
                groups.append(cur)
                cur = [c, c]
            cur[1] = c
        groups.append(cur)
        for a, b in groups:
            s0, s1 = max(0.0, a - WIN), min(L, b + WIN)
            base = np.interp(st, [s0, s1], np.interp([s0, s1], st, z))
            m = (st >= s0) & (st <= s1)
            hump = float(np.max(z[m] - base[m]))
            if hump >= HUMP_MIN:
                found.setdefault(r["id"], []).append([round(s0, 1), round(s1, 1)])
                p = r["line"].interpolate((a + b) / 2)
                ke, kn = int(p.x // 1000), int(p.y // 1000)
                rows.append((round(hump, 2), r["id"], r["hw"], str(r.get("ref") or r.get("name") or ""), round(p.x), round(p.y),
                             (ke - (0 if ke % 2 else 1), kn - (kn % 2)), round(s1 - s0)))
    rows.sort(reverse=True)
    (BUILD / "buckel_unter_bruecken.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} Buckel >= {HUMP_MIN} m auf {len(found)} Wegen")
    for row in rows:
        print(f"  +{row[0]:.2f} m Weg {row[1]} {row[2]:14s} {row[3][:22]:22s} E{row[4]} N{row[5]} Block {row[6][0]}_{row[6][1]} Abschnitt {row[7]} m")
    blocks = sorted({row[6] for row in rows})
    print("Blöcke:", " ".join(f"{e}_{n}" for e, n in blocks))
    if write:
        old = dict(_load())
        old.update(found)
        FILE.write_text(json.dumps({str(k): v for k, v in old.items()}, indent=1), encoding="utf-8")
        print(f"-> {FILE}: {len(old)} Wege")
    return rows


if __name__ == "__main__":
    scan(write=sys.argv[1:2] == ["write"])
