"""Heidelberg, Paket 7 (Baukorrekturen) und 8 (Fernstufen).
python -B pipeline/paket78.py [7|8] baut ausschließlich unter build/paket78.
Voraussetzung ist ein vollständiger regulärer Bau einschließlich kn5_merged und kn5_geteilt.
Nach Änderungen der Grundmodelle Pakete neu prüfen. Aktivierung erst über die Schalter.
"""
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import sys
import numpy as np
from config import BUILD, BLENDER
import kn5_merge as km
import kn5_detailknoten as kd
import textur_teilen
from kn5 import vertex_normals

P7_AN = True
P8_AN = True
OUT = BUILD / "paket78"
MERGED = BUILD / "kn5_merged"
SHARED = BUILD / "kn5_geteilt"
XZ = [0, 2]

# Lokale AC-Koordinaten und Fahrtrichtung. Bezug ist jeweils die vermessene Straßenachse.
SITES = {
    "477_5474": ("Neulich", (2036.81, 102.328, -6204.964), (-.967, .255)),
    "475_5490": ("Bachgasse", (-264.901, 32.941, -22761.876), (1., 0.)),
    "473_5452": ("Gleis", (-1523.315, 11.153, 15933.636), (-.925083, -.379766)),
    "499_5476": ("Im Rot", (23801.678, 54.751, -8094.491), (-.398312, -.917250)),
    "487_5472": ("Kirchenstrasse", (12099.467, 20.368, -4045.943), (-.622294, -.782784)),
}
# Engstellen: nur die eingemessenen Eckpunkte der einzelnen Häuser zurücksetzen.
# Die geneigte Dachfläche im Neulich bleibt in ihrer Ebene. Hinterkante und First bleiben stehen.
CORNERS = {
    "Neulich": [(-.03, .19, 1.21, 2.90, 2.68), (-4.71, 2.57, .81, 1.89, 1.76),
                (-9.27, 4.83, .26, .62, .55), (4.64, .43, .11, 1.62, 0.)],
    "Bachgasse": [(-.05, .61, .32, 2.58, 0.), (6.54, -.04, .16, 1.22, 0.)],
}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_flat(src):
    model = km.parse(src.read_bytes())
    if model is None:
        raise ValueError(f"{src} hat eine andere Knotenstruktur")
    return model


def write_flat(dst, model, meshes):
    head, root, _ = model
    with dst.open("wb") as f:
        f.write(head)
        f.write(struct.pack("<I", 1) + km._s(root["name"]) + struct.pack("<I?", len(meshes), root["active"]) + root["mat"])
        for m in meshes:
            assert len(m["v"]) <= 65000 and len(m["i"]) <= 60000 and m["i"].max() < len(m["v"])
            assert np.isfinite(m["v"]).all()
            b = km._mesh_bytes(m["name"], m["v"], m["i"], m, m["lin"], m["lout"])
            if "sphere" in m:
                b = b[:-17] + struct.pack("<4f", *m["sphere"]) + b[-1:]
            f.write(b)


def fade(d, inner, outer):
    f = np.clip((outer-d)/(outer-inner), 0., 1.)
    return f*f*(3-2*f)


def surface(site, xyz):
    """Sanfte Übergänge in Längs- und Querrichtung. Außerhalb exakt null Verschiebung."""
    name, origin, axis = site
    v = xyz - origin
    s = v[:, XZ] @ axis
    q = v[:, XZ] @ [-axis[1], axis[0]]
    if name == "Gleis":
        # Gefälle vor dem Querweg bereits vor dem bisherigen Scheitel beginnen lassen.
        t = np.clip((s+20.)/22., 0., 1.)
        y = 3.49 - 4.16*t*t*(3-2*t) + .55*t*(1-t)**2
        w = fade(abs(s+9), 10, 11) * fade(abs(q), 3., 8.)
    elif name == "Im Rot":
        y = .055*s - .058*q - .018
        # Die benachbarte Fahrspur am Hang darf nicht mit abgesenkt werden.
        w = fade(abs(s), 1.9, 5.7) * fade(abs(q), 2.45, 3.28)
    else:
        y = .25 + .033*s + .014*s*s
        w = fade(abs(s), 1., 4.4) * fade(abs(q), 2.65, 4.3)
    return w * (y - v[:, 1])


def samples(t, xy):
    """Senkrechte Projektion auf lokale Dreiecke, für Markierungen und Fahrbahndetails."""
    a, b, c = t.transpose(1, 0, 2)
    u, v = b-a, c-a
    cross = lambda x, y: x[:, 0]*y[:, 2] - x[:, 2]*y[:, 0]
    den = cross(u, v)
    den[abs(den) < 1.e-9] = np.nan
    for p in xy:
        l, r = cross(p-a, v)/den, cross(u, p-a)/den
        k = (l >= -1e-5) & (r >= -1e-5) & (l+r <= 1.00001)
        h = a[:, 1] + l*u[:, 1] + r*v[:, 1]
        yield h[k]


def update(m, v, change):
    if not change.any():
        return
    touched = m["i"][change[m["i"]].any(1)]
    ids = np.unique(touched)
    normals = vertex_normals(v[:, :3], m["i"])
    valid = ids[np.linalg.norm(normals[ids], axis=1) > .5]
    v[valid, 3:6] = normals[valid]
    m["v"] = v


def buildings(site, meshes):
    name, origin, _ = site
    count = {"walls": 0, "roof": 0, "1WALL": 0}
    for m in meshes:
        kind = m["name"].split("_")[0]
        if kind not in count:
            continue
        rel = m["v"][:, :3].astype(float) - origin
        v = m["v"].copy()
        for x, z, dx, dz, dy in CORNERS[name]:
            mask = (np.hypot(rel[:, 0]-x, rel[:, 2]-z) < .024) & (abs(rel[:, 1]) < 8)
            v[mask, 0] += dx
            v[mask, 2] += dz
            v[mask & (rel[:, 1] > 0), 1] += dy
        change = np.any(v[:, :3] != m["v"][:, :3], axis=1)
        count[kind] += int(change.sum())
        update(m, v, change)
    assert min(count.values()) > 0, (name, count)
    print(name, count)


def road(site, meshes):
    name, origin, _ = site
    radius = 30 if name == "Gleis" else 8
    before, after = [], []
    for m in meshes:
        if not m["name"].startswith(("1ROAD_", "1GRASS_", "1DIRT_", "gutter_")) or m["lin"] > 0:
            continue
        v = m["v"].copy()
        use = np.linalg.norm(v[:, XZ]-np.array(origin)[XZ], axis=1) < radius
        if not use.any():
            continue
        # Gehwege und Rinnen behalten ihre kleine Höhendifferenz zur Fahrbahn.
        offset = .1 if m["name"].startswith("1ROAD_sw") else 0.
        v[use, 1] += surface(site, v[use, :3]-[0, offset, 0])
        if m["name"].startswith(("1ROAD_block", "1ROAD_trk")):
            tri = m["i"][use[m["i"]].any(1)]
            before.append(m["v"][tri, :3].astype(float))
            after.append(v[tri, :3].astype(float))
        update(m, v, v[:, 1] != m["v"][:, 1])
    old, new = np.vstack(before), np.vstack(after)
    assert .05 < np.max(abs(old-new)) < (2. if name == "Gleis" else .5)
    print(name, "max. Hoehenkorrektur", round(np.max(abs(old-new)), 3))
    return old, new


def overlays(site, meshes, old, new):
    changed = 0
    for m in meshes:
        if not m["name"].startswith(("markings_", "fd_")):
            continue
        v = m["v"].copy()
        ids = np.flatnonzero(np.linalg.norm(v[:, XZ]-np.array(site[1])[XZ], axis=1) < 32)
        pts = v[ids, :3].astype(float)
        for j, a, b in zip(ids, samples(old, pts), samples(new, pts)):
            if len(a):
                k = np.argmin(abs(a-v[j, 1]))
                if abs(a[k]-b[k]) > .0001 and abs(a[k]-v[j, 1]) < .2:
                    v[j, 1] = b[k] + (.036 if m["name"].startswith("fd_") else .03)
        change = (abs(v[:, 1]-m["v"][:, 1]) > .0001)
        changed += int(change.sum())
        update(m, v, change)
    return changed


# Rangierbahnhof, Rhein, Mallau und die beiden Heidelberger Gleisfelder.
RAIL = ("463_5478", "461_5480", "465_5478", "465_5476", "459_5482", "457_5484",
        "475_5472", "465_5474", "461_5484", "463_5476", "467_5476", "461_5482",
        "469_5476", "463_5480", "459_5480", "463_5474", "459_5484", "463_5482",
        "463_5484", "461_5478", "477_5472", "473_5472", "465_5484", "465_5480")


def rails(meshes):
    """Räumliche Teilung nur der sichtbaren Stahlprofile. Schotterbett und Fahrphysik bleiben."""
    saved = [m for m in meshes if m["name"].startswith("rail_steel_")]
    other = [m for m in meshes if not m["name"].startswith("rail_steel_")]
    assert saved and len({tuple(m[k] for k in ("mat", "layer", "cast", "rend", "lin", "vis", "transp", "active"))
                          for m in saved}) == 1
    v = np.vstack([m["v"] for m in saved])
    offsets = np.cumsum([0]+[len(m["v"]) for m in saved])
    idx = np.vstack([m["i"].astype(int)+o for m, o in zip(saved, offsets)])
    center = v[idx, :3].mean(1)[:, XZ]
    parts = []

    def split(ids):
        xy = center[ids]
        ext = np.ptp(xy, axis=0)
        if len(ids) <= 60000 and (ext.max() < 540 or len(ids) < 2800):
            used, ix = np.unique(idx[ids], return_inverse=True)
            if len(used) < 65000:
                name = saved[0]["name"] + "_nah_" + str(len(parts))
                parts.append(dict(saved[0], name=name, v=v[used], i=ix.reshape(-1, 3).astype("u2"), lout=300.))
                return
        order = ids[np.argsort(xy[:, ext.argmax()], kind="stable")]
        split(order[:len(ids)//2])
        split(order[len(ids)//2:])

    split(np.arange(len(idx)))
    assert sum(len(m["i"]) for m in parts) == len(idx)
    print(saved[0]["name"], len(saved), "->", len(parts))
    return other + parts


def abbey(path):
    src = BUILD / "landmarks.kn5"
    model = read_flat(src)
    near = [m for m in model[2] if m["name"].startswith("lm_michaelskloster_")]
    assert len({m["mat"] for m in near}) == 1
    temp = OUT / "kloster.npz"
    subprocess.run([str(BLENDER), "-b", "-t", "4", "--factory-startup", "--python-exit-code", "1",
                    "--python", str(Path(__file__).with_name("paket78_kloster.py")), "--", str(src), str(temp)], check=True)
    data = np.load(temp)
    xyz = np.vstack([m["v"][:, :3] for m in near] + [data["v"][:, :3]])
    mid = (xyz.min(0) + xyz.max(0)) / 2
    sphere = (*mid, np.linalg.norm(xyz-mid, axis=1).max()+.02)
    # Gleicher Bezug für beide Seiten des Wechsels, auch für die fünf Nahteile.
    for m in near:
        m.update(lout=6000., sphere=sphere)
    far = dict(near[0], name="lm_michaelskloster_fern", v=data["v"], i=data["i"], lin=0., lout=6000., active=False)
    write_flat(path, model, model[2]+[far])


def block(folder, key, optimize):
    name = "block_" + key + ".kn5"
    files = [name]
    model = read_flat(MERGED/name)
    meshes = model[2]
    if optimize:
        meshes = rails(meshes)
    else:
        site = SITES[key]
        if site[0] in CORNERS:
            buildings(site, meshes)
        else:
            old, new = road(site, meshes)
            overlays(site, meshes, old, new)
            extra = "fahrbahndetails_" + key + ".kn5"
            fd = read_flat(SHARED/extra)
            if overlays(site, fd[2], old, new):
                write_flat(folder/extra, fd, fd[2])
                files.append(extra)
    tmp = OUT / "arbeit"
    tmp.mkdir(exist_ok=True)
    flat, grouped = tmp/name, tmp/("detail_"+name)
    write_flat(flat, model, meshes)
    if kd.convert(flat, grouped) is None:
        raise ValueError(f"Detailknoten fehlen: {name}")
    textur_teilen.teile(grouped, folder/name)
    return files


def package(n, quick=False):
    if n not in (7, 8):
        raise ValueError(n)
    files = ["signs.kn5" if n == 7 else "landmarks.kn5"]
    folder = OUT / str(n)
    folder.mkdir(exist_ok=True, parents=True)
    if n == 7:
        import signs
        stage = OUT / "schilder"
        stage.mkdir(exist_ok=True)
        if not quick:
            original = signs.BUILD
            try:
                signs.BUILD = stage
                signs.main()
            finally:
                signs.BUILD = original
        if (stage/"ampeln.lua").read_bytes() != (BUILD/"ampeln.lua").read_bytes():
            raise ValueError("Ampelsteuerung weicht ab")
        km.merge_file(stage/"signs.kn5", folder/"signs.kn5", km.cell_for("signs.kn5"))
    else:
        abbey(folder/"landmarks.kn5")
    for key in (SITES if n == 7 else RAIL):
        files.extend(block(folder, key, n == 8))
    manifest = {}
    for name in files:
        f = folder/name
        src = source(f.name)
        manifest[f.name] = [digest(src), digest(f)]
    (folder/"stand.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def source(name):
    if name == "landmarks.kn5":
        return BUILD/name
    if name == "signs.kn5":
        return MERGED/name
    return SHARED/name


def replacements():
    """Nur vorbereitete, intakte Varianten für exakt die geprüfte Basis verwenden."""
    out = {}
    for n, enabled in ((7, P7_AN), (8, P8_AN)):
        if not enabled:
            continue
        folder = OUT/str(n)
        data = json.loads((folder/"stand.json").read_text(encoding="utf-8"))
        required = {"block_"+k+".kn5" for k in (SITES if n == 7 else RAIL)}
        required.add("signs.kn5" if n == 7 else "landmarks.kn5")
        optional = {"fahrbahndetails_"+k+".kn5" for k in SITES} if n == 7 else set()
        if not required <= data.keys() <= required | optional:
            raise RuntimeError(f"Unvollständiges oder fremdes Paket {n}")
        for name, (base, new) in data.items():
            f = folder/name
            if (f.parent != folder or f.name != name or name in out or digest(f) != new
                    or digest(source(name)) not in (base, new)):
                raise RuntimeError(f"Paket {n} bitte neu bauen und prüfen: {name}")
            out[name] = f
    return out


if __name__ == "__main__":
    for n in sys.argv[1:] or ["7", "8"]:
        if n not in ("7", "8"):
            raise SystemExit("paket78.py [7|8]")
        package(int(n))

