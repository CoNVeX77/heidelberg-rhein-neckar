"""Zäune, Mauern und Hecken aus OpenStreetMap, kartenweit.

  Zäune   barrier=fence: Alpha-Textur je Bauart, Pfosten alle 2,5 m.
          Stabgitter (metal_bars/metal/railing), Maschendraht (chain_link),
          Holzlatten (wood/pales/picket/board), Jägerzaun (split_rail/lattice/hurdle).
          Ohne fence_type entscheidet die Wege-ID (fest, nicht zufällig je Bau).
  Mauern  barrier=wall: 0,3 m stark. Material aus material= (stone/sandstone -> Bruchstein bzw. Sandstein, brick -> Ziegel,
          concrete -> Beton), sonst je Wege-ID Sandstein/Putz/Beton/Bruchstein.
  Hecken  barrier=hedge: 0,8 m tiefer Block mit Blatttextur.

Nicht hier: Stützmauern (stuetzmauern.py, Geländestufe), Stadtmauern (city_wall), Leitplanken, Zäune und Hecken in Parks
(parks_build.py), Hockenheimring (hockenheim_venue.py). Linien werden an jeder ebenerdigen Fahrbahn (w/2 + 0,3 m), an
Gleisen (3,0 m) und an Toren aus details.pkl (0,8 m) unterbrochen. Rein visuell, keine Kollision.
Je 2-km-Block eine Datei build/zaeune/zaeune_<E>_<N>.kn5, Netze in 200-m-Zellen; Zäune bis 250 m, Mauern/Hecken bis 400 m.

    python zaeune.py scan     OSM -> data/osm/zaeune.pkl
    python zaeune.py          -> build/zaeune/zaeune_*.kn5

Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import collections
import pickle
import struct
import sys

import numpy as np
import shapely

from config import BUILD, E_MIN, E_MAX, N_MIN, N_MAX, ORIGIN_E, ORIGIN_N, OSM_DIR

FILE = OSM_DIR / "zaeune.pkl"
AUSGABE = BUILD / "zaeune"
BASE_H = 100.0
LOD_ZAUN, LOD_MASSIV = 250.0, 400.0
ZELLE = 200.0
RAIL_CLEAR = 3.0
TOR_FREI = 0.8
SCHRITT = 3.0
HOCKENHEIMRING = shapely.box(467500, 5462500, 470500, 5465500)

# Zaun-Atlas: 4 Zeilen (je 128 px hoch, 256 px = 2,5 m breit)
ZAUN_ZEILE = {"stab": 0, "masche": 1, "latten": 2, "jaeger": 3}
ZAUN_TYP = {"metal_bars": "stab", "metal": "stab", "railing": "stab", "bars": "stab", "chain_link": "masche",
            "wire": "masche", "barbed_wire": "masche", "electric": "masche", "wood": "latten", "pales": "latten",
            "picket": "latten", "board": "latten", "split_rail": "jaeger", "lattice": "jaeger", "hurdle": "jaeger"}
ZAUN_H = {"stab": 1.6, "masche": 1.4, "latten": 1.1, "jaeger": 0.9}
MAUER_MAT = {"stone": "bruch", "sandstone": "sandstein", "brick": "ziegel", "concrete": "beton", "plaster": "putz",
             "masonry": "bruch", "granite": "bruch"}


def _hoehe(t):
    try:
        return float(str(t.get("height", "")).replace(",", ".").replace("m", "").strip())
    except ValueError:
        return None


# ---------------------------------------------------------------- Daten
def scan():
    import osmium
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    out = []

    class H(osmium.SimpleHandler):
        def way(self, w):
            t = w.tags
            b = t.get("barrier")
            if b not in ("fence", "wall", "hedge"):
                return
            if t.get("bridge", "no") != "no" or t.get("layer", "0") not in ("0", "") or t.get("indoor") == "yes" \
                    or t.get("wall") in ("city_wall", "retaining_wall", "noise_barrier"):
                return
            try:
                ll = np.array([(nd.lon, nd.lat) for nd in w.nodes if nd.location.valid()])
            except Exception:  # noqa: BLE001
                return
            if len(ll) < 2:
                return
            xy = np.column_stack(tr.transform(ll[:, 0], ll[:, 1]))
            if not (E_MIN * 1000 <= xy[:, 0].min() and xy[:, 0].max() <= E_MAX * 1000
                    and N_MIN * 1000 <= xy[:, 1].min() and xy[:, 1].max() <= N_MAX * 1000):
                return
            out.append(dict(id=w.id, art=b, xy=xy, h=_hoehe(t), typ=t.get("fence_type", ""),
                            mat=t.get("material", ""), wall=t.get("wall", "")))

    H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True, idx="flex_mem")
    pickle.dump(out, open(FILE, "wb"))
    lang = collections.Counter()
    for o in out:
        lang[o["art"]] += shapely.LineString(o["xy"]).length
    print(len(out), "Linien ->", FILE, dict(collections.Counter(o["art"] for o in out)),
          {k: f"{v / 1000:.0f} km" for k, v in lang.items()})


# ---------------------------------------------------------------- Texturen
def _dds_rgba_mips(rgba):
    """A8R8G8B8-DDS mit Mipmaps; Alpha je Stufe gemittelt und mit 0,5 als Schwelle nachgeschärft (Alpha-Test)."""
    from PIL import Image
    a = np.asarray(rgba, np.uint8)
    h, w = a.shape[:2]
    stufen, img = [], Image.fromarray(a, "RGBA")
    while True:
        arr = np.asarray(img, np.uint8).copy()
        if stufen:                                   # dünne Drähte nicht verschwinden lassen
            al = arr[..., 3].astype(np.float32)
            arr[..., 3] = np.where(al > 70, 255, 0)
        stufen.append(arr[..., [2, 1, 0, 3]].tobytes())
        if img.width == 1 and img.height == 1:
            break
        img = img.resize((max(1, img.width // 2), max(1, img.height // 2)), Image.BOX)
    hdr = struct.pack("<4sIIIIIII44xIIIIIIIIIIIII", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x8 | 0x20000, h, w, w * 4,
                      0, len(stufen), 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000,
                      0x1000 | 0x400000 | 0x8, 0, 0, 0, 0)
    return hdr + b"".join(stufen)


def zaun_atlas():
    import textures
    W, Hz = 256, 128
    rgba = np.zeros((Hz * 4, W, 4), np.uint8)
    yy, xx = np.mgrid[0:Hz, 0:W]
    n = textures._noise(256, [(4, 6), (20, 4)], 31)[:Hz, :W]

    def zeile(k, maske, farbe):
        r = rgba[k * Hz:(k + 1) * Hz]
        r[..., :3] = np.clip(np.array(farbe, np.float32) + n[..., None], 0, 255)
        r[..., 3] = np.where(maske, 255, 0)
    # Stabgitter anthrazit: Pfosten, Doppelstäbe waagrecht oben/unten, senkrechte Stäbe alle 5 cm
    m = (xx % 13 < 2) | (xx < 6) | (np.abs(yy - 8) < 2) | (np.abs(yy - 12) < 1) | (np.abs(yy - 118) < 2)
    m |= (np.abs(yy - 64) < 1) & (xx % 2 == 0)
    zeile(0, m, (34, 37, 39))
    # Maschendraht grün: Rauten 5 cm, Spanndrähte, Rundpfosten
    d1, d2 = (xx + yy) % 10, (xx - yy) % 10
    m = (d1 == 0) | (d2 == 0) | (xx < 5) | (np.abs(yy - 4) < 1) | (np.abs(yy - 64) < 1) | (np.abs(yy - 124) < 1)
    zeile(1, m, (38, 66, 44))
    # Holzlatten: Latten 8 cm mit 4 cm Abstand, zwei Querriegel, oben spitz
    lx = xx % 12
    spitze = yy >= 6 + np.abs(lx - 4)
    m = ((lx < 8) & spitze & (yy < 124)) | (np.abs(yy - 28) < 4) | (np.abs(yy - 100) < 4) | (xx < 10)
    zeile(2, m, (108, 78, 52))
    # Jägerzaun: gekreuzte Rundhölzer zwischen zwei Längsriegeln
    d1, d2 = (xx + yy) % 40, (xx - yy) % 40
    m = ((d1 < 4) | (d2 < 4)) & (yy > 6) & (yy < 118)
    m |= (np.abs(yy - 14) < 4) | (np.abs(yy - 108) < 4) | (xx < 10)
    zeile(3, m, (104, 78, 50))
    return _dds_rgba_mips(rgba)


def _bc1(img):
    from PIL import Image
    from dds import dds_bc1
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


def hecke_tex():
    import textures
    S = 256
    n1 = textures._noise(S, [(2, 1.0), (10, 1.0), (40, 0.7)], 41)
    img = np.empty((S, S, 3), np.float32)
    img[:] = (30, 52, 26)
    img += n1[..., None] * np.array([1.3, 2.0, 1.0])
    r = np.random.default_rng(41)
    hell = r.random((S, S)) > 0.93                   # einzelne helle Blätter
    img[hell] += (26, 34, 14)
    dunkel = textures._noise(S, [(6, 1.0)], 42) < -6  # Löcher im Laub
    img[dunkel] *= 0.4
    return _bc1(img)


def mauer_tex(name):
    import textures
    S = 256
    if name == "bruch":
        import burgen
        from PIL import Image
        img = burgen._tex_bruchstein(burgen.STEIN_S, (176, 166, 146), 11)
        img = np.asarray(Image.fromarray(np.asarray(img, np.uint8)).resize((256, 256), Image.LANCZOS), np.float32)
        return _bc1(img)
    if name == "sandstein":
        import burgen
        img = burgen._tex_sandstein(S).astype(np.float32)           # rote Sandsteinmauer, gedeckt
        img = img.mean(2, keepdims=True) * 0.35 + img * 0.65
        return _bc1(img * 0.7)
    n = textures._noise(S, [(1, 4), (8, 4), (40, 3)], 51)
    img = np.empty((S, S, 3), np.float32)
    if name == "ziegel":                              # Ziegel 24 x 7 cm bei 1 m = 256 px
        img[:] = (128, 62, 48)
        yy, xx = np.mgrid[0:S, 0:S]
        reihe = yy // 18
        fuge = (yy % 18 < 2) | (((xx + (reihe % 2) * 31) % 62) < 2)
        img += n[..., None]
        img[fuge] = (150, 144, 134)
    elif name == "beton":
        img[:] = (132, 131, 126)
        img += n[..., None] * 1.2
        img[::128] *= 0.85
    else:                                             # Putz hell
        img[:] = (176, 168, 152)
        img += n[..., None] * 0.8
    img[:12] *= 0.8                                   # Abdeckung/Schmutzkante oben (v = 0 oben)
    return _bc1(img)


# ---------------------------------------------------------------- Geometrie
class Netz:
    def __init__(self):
        self.V, self.N, self.T, self.UV = [], [], [], []
        self.n = 0

    def add(self, V, N, T, UV):
        self.V.append(np.asarray(V, np.float32)); self.N.append(np.asarray(N, np.float32))
        self.T.append(np.asarray(T) + self.n); self.UV.append(np.asarray(UV, np.float32))
        self.n += len(V)

    def mesh(self):
        return np.vstack(self.V), np.vstack(self.N), np.vstack(self.T), np.vstack(self.UV)


def _ac(x, y, z):
    return np.column_stack([np.asarray(x) - ORIGIN_E, np.asarray(z) - BASE_H, ORIGIN_N - np.asarray(y)])


def zaun(Z, pts, z, h, zeile):
    """beidseitige Fläche; u = Länge / 2,5 m, v in der Atlaszeile (oben 0)."""
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]) / 2.5
    v0, v1 = (zeile + 0.02) / 4, (zeile + 0.98) / 4
    n = len(pts)
    unten = _ac(pts[:, 0], pts[:, 1], z - 0.05)
    oben = _ac(pts[:, 0], pts[:, 1], z + h)
    V = np.vstack([unten, oben])
    UV = np.vstack([np.column_stack([d, np.full(n, v1)]), np.column_stack([d, np.full(n, v0)])])
    T = []
    for i in range(n - 1):
        a, b, c, e = i, i + 1, n + i + 1, n + i
        T += [[a, b, c], [a, c, e], [a, c, b], [a, e, c]]
    Z.add(V, np.tile([0, 1, 0], (len(V), 1)), T, UV)


def block_strang(M, pts, z, h, w, unten=0.4):
    """Mauer/Hecke: zwei Seiten, Krone, Stirnseiten. UV in Metern (Textur = 1 m bzw. 2 m)."""
    t = np.gradient(pts, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    q = np.column_stack([-t[:, 1], t[:, 0]])
    L, R = pts + q * w / 2, pts - q * w / 2
    h = np.broadcast_to(np.asarray(h, float), (len(pts),))
    lo, hi = z - unten, z + h
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = len(pts)
    nq = np.column_stack([q[:, 0], np.zeros(n), -q[:, 1]])   # AC: z = -y
    for seite, sg in ((L, 1), (R, -1)):
        V = np.vstack([_ac(seite[:, 0], seite[:, 1], lo), _ac(seite[:, 0], seite[:, 1], hi)])
        UV = np.vstack([np.column_stack([s, h + unten]), np.column_stack([s, np.zeros(n)])])
        T = []
        for i in range(n - 1):
            a, b, c, e = i, i + 1, n + i + 1, n + i
            T += [[a, c, b], [a, e, c]] if sg > 0 else [[a, b, c], [a, c, e]]
        M.add(V, np.vstack([nq * sg, nq * sg]), T, UV)
    V = np.vstack([_ac(L[:, 0], L[:, 1], hi), _ac(R[:, 0], R[:, 1], hi)])
    UV = np.vstack([np.column_stack([s, np.zeros(n)]), np.column_stack([s, np.full(n, w)])])
    T = []
    for i in range(n - 1):
        a, b, c, e = i, i + 1, n + i + 1, n + i
        T += [[a, b, c], [a, c, e]]
    M.add(V, np.tile([0, 1, 0], (len(V), 1)), T, UV)
    for k, sg in ((0, -1), (-1, 1)):
        V = _ac([L[k, 0], R[k, 0], R[k, 0], L[k, 0]], [L[k, 1], R[k, 1], R[k, 1], L[k, 1]], [lo[k], lo[k], hi[k], hi[k]])
        nn = [t[k, 0] * sg, 0, -t[k, 1] * sg]
        M.add(V, [nn] * 4, [[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], [[0, h[k] + unten], [w, h[k] + unten], [w, 0], [0, 0]])


def block(e, n):
    ke, kn = int(e // 1000), int(n // 1000)
    return (ke if ke % 2 else ke - 1, kn // 2 * 2)


# ---------------------------------------------------------------- Bau
def build():
    import gehweg_dz
    from geo import sample
    from kn5 import KN5
    from roads import load_roads
    import ausstattung_ost                          # Ost-Erweiterung HINTER den Altbestand (ausstattung_ost.py)
    L = pickle.load(open(FILE, "rb")) + ausstattung_ost.laden_ost("zaeune")
    import ausstattung_nord                         # Nord + hessischer Rand, ganz hinten (ausstattung_nord.py)
    L = L + ausstattung_nord.laden_nord("zaeune")
    rs = [w for w in load_roads() if not w["tunnel"] and not w["bridge"]]
    sperre = [w["line"].buffer(w["w"] / 2 + 0.3) for w in rs]
    rl = pickle.load(open(OSM_DIR / "rail.pkl", "rb"))["rails"]
    sperre += [shapely.LineString(np.asarray(q["xy"])[:, :2]).buffer(RAIL_CLEAR) for q in rl if len(q["xy"]) >= 2]
    D = pickle.load(open(OSM_DIR / "details.pkl", "rb")) + ausstattung_ost.laden_ost("details")   # Ost-Tore
    D = D + ausstattung_nord.laden_nord("details")  # Nord-Tore
    sperre += [shapely.Point(o["xy"]).buffer(TOR_FREI) for o in D if o["art"] in ("tor", "schranke")]
    P = pickle.load(open(OSM_DIR / "parks.pkl", "rb"))
    sperre += [shapely.from_wkb(p["wkb"]) for p in P["parks"]]
    sperre.append(HOCKENHEIMRING)
    import schleusen                                # kein Zaun über offenen Schleusenkammern (Hafenschleuse MA)
    sperre += [k.buffer(0.5) for k, _ in schleusen._kammern()]
    st = shapely.STRtree(sperre)
    print(f"{len(L)} Linien, {len(sperre)} Sperrflächen")

    teile = []                                      # (art, stil, xy)
    weg = collections.Counter()
    for o in L:
        ln = shapely.LineString(o["xy"])
        idx = st.query(ln, predicate="intersects")
        rest = ln.difference(shapely.union_all([sperre[i] for i in idx])) if len(idx) else ln
        stuecke = [g for g in getattr(rest, "geoms", [rest]) if g.geom_type == "LineString" and g.length >= 1.5]
        weg["gekürzt"] += len(idx) > 0
        if o["art"] == "fence":
            stil = ZAUN_TYP.get(o["typ"]) or ("stab", "masche", "masche", "stab", "latten")[o["id"] % 5]
            h = float(np.clip(o["h"] or ZAUN_H[stil], 0.6, 2.5))
        elif o["art"] == "wall":
            stil = MAUER_MAT.get(o["mat"]) or ("sandstein", "putz", "beton", "putz", "bruch")[o["id"] % 5]
            h = float(np.clip(o["h"] or 1.3, 0.4, 3.0))
        else:
            stil = "hecke"
            h = float(np.clip(o["h"] or 1.5, 0.6, 3.5))
        for g in stuecke:
            teile.append((o["art"], stil, h, np.asarray(g.coords)))
    # Punkte entlang (3 m), Höhe Gelände + Gehwegaufschlag
    alle, grenzen = [], [0]
    for _, _, _, xy in teile:
        ls = shapely.LineString(xy)
        nseg = max(1, int(np.ceil(ls.length / SCHRITT)))
        # Knickpunkte behalten: Originalpunkte + Zwischenpunkte
        dd = np.unique(np.concatenate([np.linspace(0, ls.length, nseg + 1),
                                       [ls.project(shapely.Point(p)) for p in xy]]))
        pts = np.array([ls.interpolate(d).coords[0] for d in dd])
        alle.append(pts)
        grenzen.append(grenzen[-1] + len(pts))
    A = np.vstack(alle)
    Z = np.asarray(sample(A[:, 0], A[:, 1], nan=True), float) + gehweg_dz.lookup(A[:, 0], A[:, 1])
    Z = ausstattung_nord.hoehe("zaeune", A[:, 0], A[:, 1], Z)
    je = collections.defaultdict(lambda: collections.defaultdict(Netz))
    zaehl, laenge = collections.Counter(), collections.Counter()
    for j, (art, stil, h, _) in enumerate(teile):
        pts, z = A[grenzen[j]:grenzen[j + 1]], Z[grenzen[j]:grenzen[j + 1]]
        ok = np.isfinite(z)
        if ok.sum() < 2:
            weg["ohne Gelände"] += 1
            continue
        pts, z = pts[ok], z[ok]
        # an Blockgrenzen teilen: Zuordnung je Teilstück über die Mitte, Stücke von höchstens 60 m
        for a in range(0, len(pts) - 1, 20):
            p, q = pts[a:a + 21], z[a:a + 21]
            if len(p) < 2:
                continue
            m = p.mean(0)
            B = je[block(m[0], m[1])]
            if art == "fence":
                zaun(B["zaun"], p, q, h, ZAUN_ZEILE[stil])
            elif art == "wall":
                block_strang(B[f"mauer_{stil}"], p, q, h, 0.3)
            else:
                hh = h + 0.12 * np.sin(np.arange(len(p)) * 1.7 + j)   # Schnittkante nicht ganz gerade
                block_strang(B["hecke"], p, q, hh, 0.8, unten=0.3)
        zaehl[f"{art}:{stil}"] += 1
        laenge[art] += shapely.LineString(pts).length
    AUSGABE.mkdir(parents=True, exist_ok=True)
    for alt in AUSGABE.glob("zaeune_*.kn5"):
        alt.unlink()                                   # nur eigene Ausgabe, wird neu geschrieben
    tex = {"zaun": zaun_atlas(), "hecke": hecke_tex()}
    for s_ in ("sandstein", "putz", "beton", "bruch", "ziegel"):
        tex[f"mauer_{s_}"] = mauer_tex(s_)
    pr = {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.04, "ksSpecularEXP": 10.0, "ksEmissive": (0.0, 0.0, 0.0),
          "ksAlphaRef": 0.0}
    ntri = 0
    for (be, bn), netze in sorted(je.items()):
        k = KN5(f"zaeune_{be}_{bn}")
        for name, M in sorted(netze.items()):
            if not M.V:
                continue
            k.add_texture(f"zn_{name}.dds", tex[name])
            if name == "zaun":
                k.add_material("zn_zaun", "ksPerPixelAT", dict(pr, ksAlphaRef=0.5), {"txDiffuse": "zn_zaun.dds"},
                               alpha_tested=True)
            else:
                # Mauern wurden im Testbild in der Sonne fast weiß bzw. lachsfarben -> gedämpft
                k.add_material(f"zn_{name}", "ksPerPixel",
                               dict(pr, ksAmbient=0.3, ksDiffuse=0.34) if name.startswith("mauer") else pr,
                               {"txDiffuse": f"zn_{name}.dds"})
            V, N, T, UV = M.mesh()
            if name.startswith("mauer"):
                UV = UV.copy(); UV[:, 0] /= 2.0; UV[:, 1] /= 2.0   # Mauertextur = 2 m
            k.add_mesh(f"zn_{name}", V, T, f"zn_{name}", normals=N, uv=UV, cast_shadows=name != "zaun",
                       lod_out=LOD_ZAUN if name == "zaun" else LOD_MASSIV, group=f"zn_{name}")
            ntri += len(T)
        k.flush_groups(cell=ZELLE)
        k.write(AUSGABE / f"zaeune_{be}_{bn}.kn5")
    print(f"weggelassen/gekürzt: {dict(weg)}")
    print({k: f"{v / 1000:.0f} km" for k, v in laenge.items()}, dict(zaehl))
    print(f"-> {AUSGABE} ({len(je)} Blöcke, {ntri} Dreiecke)")


if __name__ == "__main__":
    if sys.argv[1:] == ["scan"]:
        scan()
    else:
        build()
