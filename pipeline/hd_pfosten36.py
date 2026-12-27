"""Freie Sicht auf Autobahnschilder. Nur vorhandene Metallpfosten versetzen."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import kn5_read as kn5


def measure(path):
    _, mats, meshes, _ = kn5.read(path)
    metal = [m for m in meshes if m["name"].startswith("hw_lamp_metal") and mats[m["mat"]]["name"] == "lamp_metal"]
    data = np.vstack([m["v"][:, :3] for m in metal]).astype(float)
    ends = np.cumsum([len(m["v"]) for m in metal])
    tree = cKDTree(data[:, [0, 2]])
    for m in meshes:
        if not m["name"].startswith("hw_exit_signs"):
            continue
        for board in m["v"].reshape(-1, 4, 11):
            a, b = board[0, :3].astype(float), board[1, :3].astype(float)
            right = b - a
            width = np.linalg.norm(right)
            if not np.allclose(board[:, 6], [board[:, 6].min(), board[:, 6].max(), board[:, 6].max(), board[:, 6].min()]):
                raise ValueError("Unerwartete Leserichtung")
            right /= width
            back = np.array([right[2], 0., -right[0]])
            center = (a + b) * .5
            arrow = abs(width - 2.2) < .005
            if not arrow and abs(width - .5) > .005:
                raise ValueError("Unerwartete Tafelbreite")
            for shift in ((-.8, .8) if arrow else (0.,)):
                axis = center + shift * right
                ids = np.array(tree.query_ball_point(axis[[0, 2]], .12), dtype=int)
                base = center[1] - (1.5 if arrow else .9)
                top = center[1] + (1.1 if arrow else 1.5)
                ids = np.sort(ids[(abs(data[ids, 1] - base) < .005) | (abs(data[ids, 1] - top) < .005)])
                if len(ids) != 12 or not np.all(np.diff(ids) == 1):
                    raise ValueError((axis, len(ids)))
                j = np.searchsorted(ends, ids[0], side="right")
                mesh = metal[j]
                idx = ids - (ends[j] - len(mesh["v"]))
                linked = mesh["i"][np.isin(mesh["i"], idx).any(axis=1)]
                if not np.array_equal(np.unique(linked), idx):
                    raise ValueError("Geteilter Pfosten")
                depths = (data[ids] - center) @ back
                yield mesh, idx, back, depths, arrow, center


def correct(src, dst):
    raw = bytearray(src.read_bytes())
    changed = set()
    for mesh, idx, back, depths, arrow, center in measure(src):
        if not (depths.min() < 0 < depths.max() and abs(depths.mean()) < .003):
            raise ValueError("Abweichender Pfostenstand")
        start = mesh["vertex_offset"]
        if (start, int(idx[0])) in changed:
            raise ValueError("Doppelter Pfosten")
        changed.add((start, int(idx[0])))
        vb = np.frombuffer(raw, '<f4', count=mesh["v"].size, offset=start).reshape(-1, 11)
        vb[idx, :3] += back * .06
    with dst.open("xb") as f:
        f.write(raw)
    result = [(arrow, float(depth.min())) for m, i, back, depth, arrow, center in measure(dst)]
    if sum(arrow for arrow, _ in result) != 80 or min(d for _, d in result) < .017:
        raise ValueError("Stützen schneiden die Schildfläche")
    return len(result), min(d for _, d in result)
