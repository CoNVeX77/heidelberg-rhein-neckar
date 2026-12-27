"""Lokale Ausrundungen in exportierten Heidelberg-Blöcken, P36."""
from pathlib import Path
import numpy as np
import kn5_read as k
# Ost, Nord, z der Straßenebene, normierte Fahrtrichtung, halbe Länge und Kernbreite
SITES = {
    'Roter': (471634, 5457204, 105.5, 0.9757, 0.2193, 44, 6),
    'Hemsbach': (473198, 5493523, 100.8, -0.4433, 0.8964, 22, 6),
    'Einmuendung': (473352, 5493544, 97.3, 0.4374, -0.8992, 25, 6),
    'Wieblingen': (474094, 5473539, 114.3, -0.8202, -0.5721, 24, 7),
    'A656': (473452, 5474028, 115.5, 0.1551, 0.9879, 25, 6),
    'B44': (459577, 5481803, 100.2, 0.7114, -0.7028, 24, 6),
    'B36': (464575, 5477020, 100, -0.6282, -0.7781, 40, 6),
    'L533': (493976, 5453149, 176.4, -0.6781, 0.7349, 43, 6),
    'B3': (474884, 5495882, 103.3, 0.13, -0.9915, 34, 6),
}

def filename(e, n, *args):
    return f'block_{(e - 1000) // 2000 * 2 + 1}_{n // 2000 * 2}.kn5'

def sites_for(name):
    for key, site in SITES.items():
        if filename(*site) == name or (key == 'A656' and name == 'block_473_5472.kn5'):
            yield key

def local(m, site):
    e, n, z, x, y, _, _ = site
    v = m['v'].astype(float)
    a = v[:, 0] + (476000 - e)
    b = 5469000 - n - v[:, 2]
    return np.column_stack((a * x + b * y, b * x - a * y, v[:, 1] + (100 - z)))

def triangles(meshes, site):
    L = site[5]
    for m in meshes:
        tag = m['name']
        if not tag.startswith('1ROAD') or '_sw_' in tag:
            continue
        t = local(m, site)[m['i']]
        ok = (t.min(axis=1) < [L + 8, 15, 7]).all(1) & (t.max(axis=1) > [-L - 8, -15, -7]).all(1)
        if ok.any():
            yield (tag, t[ok])

def sample(tri, s, t):
    s, t = np.broadcast_arrays(s, t)
    hi = np.full(s.shape, -np.inf)
    lo = -hi
    for a, b, c in tri:
        b = b - a
        c = c - a
        det = b[0] * c[1] - b[1] * c[0]
        if abs(det) < 1e-08:
            continue
        dx = s - a[0]
        dy = t - a[1]
        u = (dx * c[1] - dy * c[0]) / det
        v = (dy * b[0] - dx * b[1]) / det
        ok = (u >= -1e-07) & (v >= -1e-07) & (u + v <= 1.0000001)
        h = a[2] + b[2] * u + c[2] * v
        np.maximum(hi, h, out=hi, where=ok)
        np.minimum(lo, h, out=lo, where=ok)
    return (hi, lo)
# Station in m, Höhe relativ zur Straßenebene in m. Die freie Höhe der
# Roter Straße unter der A5 bleibt durch Absenken der Kuppe erhalten.
CONTROLS = {
    'Roter': [(-44, -0.78), (-30, -0.79), (-21, -0.68), (-10, -0.33), (1, 0.008), (13, 0.136), (24, 0.13), (44, 0.09)],
    'Hemsbach': [(-22, 0.56), (-13, 0.4), (-6, 0.205), (0, 0.14), (8, 0.066), (15, 0.008), (22, -0.13)],
    'Einmuendung': [(-25, 0.016), (-16, -0.02), (-10, 0.01), (-4, 0.098), (3, 0.19), (10, 0.21), (25, 0.21)],
    'Wieblingen': [(-24, 0.91), (-16, 0.56), (-8, 0.286), (-2, 0.163), (3, 0.126), (8, 0.167), (15, 0.378), (24, 0.6)],
    'A656': [(-25, 0.19), (-14, 0.15), (-8, 0.107), (-2, 0.026), (5, -0.116), (13, -0.252), (20, -0.295), (25, -0.31)],
    'B44': [(-24, 0.85), (-16, 0.318), (-10, 0.045), (-5, -0.041), (1, -0.078), (10, -0.162), (17, -0.22), (24, -0.26)],
    'B36': [(-26, 0.23), (-18, 0.09), (-11, 0.018), (-6, 0.046), (0, 0.244), (7, 0.63), (15, 1.11), (22, 1.4), (29, 1.53), (40, 1.53)],
    'L533': [(-43, 4.52), (-20, 2.23), (-10, 1.222), (0, 0.249), (10, -0.635), (20, -1.45), (30, -2.16), (43, -2.92)],
    'B3': [(-34, -0.53), (-24, -0.38), (-14, -0.17), (-5, 0.06), (4, 0.224), (12, 0.303), (20, 0.297), (34, 0.135)],
}

def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)

def profile(key):
    from scipy.interpolate import CubicSpline
    return CubicSpline(*zip(*CONTROLS[key]), bc_type='natural')

def reshape(key, ms, raw):
    site = SITES[key]
    L, W = site[-2:]
    curve = profile(key)
    parts = list(triangles(ms, site))
    if not parts:
        raise ValueError(key)
    tr = np.concatenate([t for _, t in parts])
    changed = {}
    # Transform street, bridge, shoulders and markings together. Preserve
    # offsets for guardrails, parapets, sidewalks and lower road levels.
    for m in ms:
        tag = m['name']
        if not tag.startswith(('1ROAD', '1WALL', '1GRASS', 'bridge_', 'markings_', 'gutter_', '1KERB')):
            continue
        p = local(m, site)
        idx = np.flatnonzero((abs(p[:, 0]) < L) & (abs(p[:, 1]) < W + 6))
        if not len(idx):
            continue
        s, t, h = p[idx].T
        target = curve(s)
        if key == 'B36':
            target += smooth((s + 1.25) / 12) * smooth((27 - s) / 10) * (0.024 * t + 0.77 * smooth((t - 1.95) / 4.3))
        core = tag.startswith('1ROAD') and '_sw_' not in tag
        w = smooth((L - abs(s)) / (L * 0.56)) * smooth((W + 6 - abs(t)) / 6)
        if core:
            delta = target - h
            w *= smooth(((1.6 if key == 'B36' else 0.68) - abs(delta)) / 0.24)
        else:
            # Sample the original pavement directly where possible. At outer edges
            # use the nearest vertex of the corresponding level as a displacement.
            hi, lo = sample(tr, s, t)
            from scipy.spatial import cKDTree
            pts = tr.reshape(-1, 3)
            pts = pts[abs(pts[:, 2] - curve(pts[:, 0])) < 0.55]
            dist, near = cKDTree(pts[:, :2]).query(np.stack((s, t), axis=1))
            ref = np.where(abs(hi - target) < (0.58 if key != 'B36' else 1.45), hi, pts[near, 2])
            delta = np.where(abs(hi - target) < (0.58 if key != 'B36' else 1.45), target - ref, curve(pts[near, 0]) - ref)
            delta *= smooth((5 - dist) / 3.5) if not tag.startswith('markings_') else 1
            w *= smooth((3.5 - abs(h - ref)) / 1.8)
            if tag.startswith(('1GRASS', '1WALL_level')):
                # The terrain seam itself shares the road's elevation.
                delta = np.where((dist < 0.012) & (abs(h - pts[near, 2]) < 0.025), curve(pts[near, 0]) - pts[near, 2], delta)
        dh = delta * w
        if not np.any(abs(dh) > 1e-06):
            continue
        v = np.frombuffer(raw, '<f4', count=m['v'].size, offset=m['vertex_offset']).reshape(-1, 11)
        v[idx, 1] = m['v'][idx, 1].astype(float) + dh
        changed[tag] = [int((abs(dh) > 1e-06).sum()), round(float(abs(dh).max()), 4)]
        if core:
            # Rotate the shading basis only where the surface actually moved.
            tri = m['i'].astype(int)
            use = tri[np.any(np.isin(tri, idx[abs(dh) > 1e-06]), axis=1)]
            for_norm = np.unique(use)

            def normals(vertices):
                a, b, c = vertices[use, :3].astype(float).transpose(1, 0, 2)
                n = np.cross(b - a, c - a)
                out = np.zeros((len(vertices), 3))
                for col in use.T:
                    np.add.at(out, col, n)
                out = out[for_norm]
                return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-10)
            before = normals(m['v'])
            after = normals(v)
            axis = np.cross(before, after)
            cos = (before * after).sum(axis=1, keepdims=True)
            if np.any(cos < -0.001):
                raise ValueError((key, tag, 'gedrehte Fläche'))
            for j in (3, 8):
                old = m['v'][for_norm, j:j + 3].astype(float)
                c = np.cross(axis, old)
                v[for_norm, j:j + 3] = old + c + np.cross(axis, c) / (1 + cos)
    if not any((t.startswith('1ROAD') for t in changed)):
        raise ValueError(key)
    return changed

def align(key, ms, raw):
    """Reproject paint onto corrected pavement and connect shoulder seams."""
    site = SITES[key]
    length, width = site[-2:]
    curve = profile(key)
    corrected = []
    for m in ms:
        if m['name'].startswith('1ROAD') and '_sw_' not in m['name']:
            v = np.frombuffer(raw, '<f4', count=m['v'].size, offset=m['vertex_offset']).reshape(-1, 11)
            corrected.append(dict(m, v=v))
    tr = np.concatenate([q for tag, q in triangles(corrected, site)])
    tr = tr[np.max(abs(tr[:, :, 2] - curve(tr[:, :, 0])), axis=1) < 1.6]
    for m in ms:
        paint = m['name'].startswith('markings_')
        if not paint and (not m['name'].startswith(('1GRASS', '1WALL_level'))):
            continue
        p = local(m, site)
        ids = np.flatnonzero((abs(p[:, 0]) < length) & (abs(p[:, 1]) < width + 3))
        if not len(ids):
            continue
        s, t, h = p[ids].T
        hi, _ = sample(tr, s, t)
        w = smooth((length - abs(s)) / (length * 0.42)) * smooth((width + 3 - abs(t)) / 3)
        v = np.frombuffer(raw, '<f4', count=m['v'].size, offset=m['vertex_offset']).reshape(-1, 11)
        current = v[ids, 1].astype(float) + 100 - site[2]
        if paint:
            ok = np.isfinite(hi) & (abs(current - hi) < 0.34)
            new = hi + 0.03
        else:
            ok = np.isfinite(hi) & (abs(current - hi) < 0.24) & (current > hi + 0.0002)
            new = hi
        v[ids[ok], 1] += ((new[ok] - current[ok]) * w[ok]).astype('f4')

def trim(source, ms, raw, keys):
    """Drop *only* fully covered independent 2-triangle safety slabs.
 Coverage is checked against decks and streets, never other safety slabs.
 Retain any part needed at a gap, also on the outside of a bend.
 """
    import struct
    import shapely as geo
    edits = []
    for key in keys:
        if key not in ('Wieblingen', 'Hemsbach', 'A656', 'B44', 'B36'):
            continue
        site = SITES[key]
        refs = list(ms)
        if key == 'A656':
            other = 'block_473_5474.kn5' if source.name == 'block_473_5472.kn5' else 'block_473_5472.kn5'
            refs += k.read(source.with_name(other))[2]
        surface = []
        slabs = []
        for m in refs:
            tag = m['name']
            if not tag.startswith('1ROAD') or '_sw_' in tag:
                continue
            v = local(m, site)
            q = v[m['i']]
            center = q.mean(axis=1)
            ok = (abs(center[:, 0]) < 28) & (abs(center[:, 1]) < 15)
            ok &= abs(q[:, :, 2] - profile(key)(q[:, :, 0])).max(axis=1) < 0.7
            done = set()
            for i in np.flatnonzero(ok):
                if i in done:
                    continue
                if 'br_' in tag:
                    pair = np.flatnonzero(np.isin(m['i'], m['i'][i]).any(axis=1))
                    if len(pair) == 2 and len(np.unique(m['i'][pair])) == 4:
                        done.update(pair)
                        if all(ok[pair]) and any((m is src for src in ms)):
                            slabs.append((m, pair, geo.union_all(geo.polygons(q[pair, :, :2]))))
                        continue
                surface.append(geo.Polygon(q[i, :, :2]))
        cover = geo.union_all(surface)
        for m, pair, slab in slabs:
            if not slab.is_valid or slab.area < 1 or slab.distance(geo.Point(0, 0)) > 8:
                continue
            if not cover.buffer(1e-05).covers(slab):
                continue
            edits.append((m, pair))
    # KN5 index/vertex counts precede the respective arrays. Remove unused
    # vertices too, processing meshes from back to front to preserve offsets.
    for offset in sorted({m['vertex_offset'] for m, pair in edits}, reverse=True):
        m = next((m for m, pair in edits if m['vertex_offset'] == offset))
        cut = np.unique(np.concatenate([pair for mesh, pair in edits if mesh is m]))
        idx = np.delete(m['i'], cut, axis=0)
        first = offset - 4
        last = offset + m['v'].nbytes + 4 + m['i'].nbytes
        vb = np.frombuffer(raw, '<f4', count=m['v'].size, offset=offset).reshape(-1, 11).copy()
        use, remap = np.unique(idx.reshape(-1), return_inverse=True)
        raw[first:last] = struct.pack('<I', len(use)) + vb[use].tobytes() + struct.pack('<I', idx.size) + remap.astype('<u2').tobytes()
    return len(edits)

def build(source, output):
    ms = k.read(source)[2]
    raw = bytearray(source.read_bytes())
    stats = {key: reshape(key, ms, raw) for key in sites_for(source.name)}
    if not stats:
        raise ValueError(source)
    for key in stats:
        align(key, ms, raw)
    removed = trim(source, ms, raw, stats)
    if removed:
        print(source.name, removed, 'vollständig abgedeckte Platten entfernt')
    output.write_bytes(raw)
    return stats

def generate(source, output):
    """Build a complete P36 candidate into a new directory. No installation."""
    import hashlib
    import json
    from hd_fahrbahn36_messung import check

    def digest(path):
        with path.open('rb') as f:
            return hashlib.file_digest(f, 'sha256').hexdigest()

    if not __debug__:
        raise RuntimeError("Validierung benötigt Python ohne -O")
    data = Path(__file__).with_name('fahrbahn36')
    known = json.loads((data / 'stand.json').read_bytes())
    inputs = {name: digest(source / name) for name in known}
    versions = [v for v in ('P34', 'Export')
                if all(inputs[name] == known[name][v]['input'] for name in known)]
    if not versions:
        raise ValueError("Unbekannte oder gemischte Basis. ROAD- und Brückenebenen erneut prüfen.")
    version = versions[0]
    output.mkdir(exist_ok=False)
    results = {}
    with np.load(data / 'spuren.npz', allow_pickle=False) as paths:
        for name in known:
            build(source / name, output / name)
        for name in known:
            src, dst = source / name, output / name
            if inputs[name] != digest(src) or digest(dst) != known[name][version]['output']:
                raise ValueError(f'Abweichende Geometrie oder Quelle in {name}')
            keys = [key for key, site in SITES.items() if name == filename(*site)]
            results.update(check(src, dst, paths, keys))
    if results.keys() != SITES.keys():
        raise ValueError('Unvollständige Prüfung')
    for key, (before, after) in results.items():
        if after[0] or after[1] > 6 or not after[4] < before[4]:
            raise ValueError(f'Profilprüfung fehlgeschlagen bei {key}')
    (output / 'messung.json').write_text(json.dumps(results, indent=2), encoding='utf8')
    print(f'{version} · {len(inputs)} Blöcke · {len(results)} Profile geprüft')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quelle', type=Path, help='Originaler Streckenordner P34 oder geprüfter Export')
    parser.add_argument('ziel', type=Path, help='Neuer Ordner unter Builds/<Lauf>/<Rechner>')
    args = parser.parse_args()
    import hd_build_paths as paths
    root = paths.project() / 'Builds'
    target = args.ziel.resolve()
    if target.parent.parent != root.resolve() or target.name not in (paths.PC, paths.NAS):
        parser.error(f'Ziel muss {root}/<Lauf>/{paths.PC} oder {root}/<Lauf>/{paths.NAS} sein')
    generate(args.quelle.resolve(), target)
