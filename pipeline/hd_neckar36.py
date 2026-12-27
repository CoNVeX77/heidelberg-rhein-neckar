"""Entfernt nur vollständige Baumkarten im Inneren des östlichen Neckars."""
import numpy as np
from pathlib import Path
import kn5_read as k
import shapely as geo
import struct

def river(path):
    polys = []
    for m in k.read(path)[2]:
        tri = m["v"][:,[0,2]].astype(float)[m["i"]]
        tri = tri[(tri[:,:,0].max(axis=1)>27500)&(tri[:,:,1].min(axis=1)<3200)]
        a = geo.polygons(tri)
        polys.extend(a[geo.is_valid(a) & (geo.area(a) > 1e-10)])
    return geo.union_all(polys)


def selection(m,water,margin):
    p=m["v"][:,:3].astype(float)[m["i"]]
    lo=p.min(axis=1)
    hi=p.max(axis=1)
    center=(lo+hi)*.5
    x,y=center[:,0],center[:,2]
    region=((x-31206)**2+(y-1197)**2 < 260**2) | ((x-29053)**2+(y-684)**2 < 260**2)
    ids=np.flatnonzero(region & (hi[:,1]-lo[:,1]>.25))
    ids=ids[geo.contains_xy(water,x[ids],y[ids])]
    if margin>0:
        ids=ids[geo.distance(water.boundary,geo.points(x[ids],y[ids]))>margin]
    return ids,center[ids][:,[0,2]].round(2),lo[ids,1]

def relevant(m):
    v=m["v"]
    return v[:,0].max()>28780 and v[:,2].min()<1470 and v[:,2].max()>410

def filter_tile(g, water):
    """Filter after randomization to keep species and rotations on land unchanged."""
    p, ids, normals, uv, count = g
    if len(p) != 8 * count or len(ids) != 8 * count:
        raise ValueError("Unerwartetes Baumformat")
    cut = selection({"v": p, "i": ids}, water, 2.)[0]
    if not len(cut):
        return g
    removed = np.unique(cut // 8)
    if len(cut) != 8 * len(removed):
        raise ValueError("Unvollständige Baumkarte")
    keep = np.delete(np.arange(count), removed)
    if not len(keep):
        return None
    ix = (keep[:,None]*8 + np.arange(8)).reshape(-1)
    new = ids[ix] - (ix - np.arange(len(ix)))[:,None]
    return p[ix], new, normals[ix], uv[ix], len(keep)


def correct(source, dst, water):
    raw = bytearray(source.read_bytes())
    _, _, meshes, dummies = k.read(source)
    if len(dummies) != 1 or dummies[0][0] != "trees_ext":
        raise ValueError("Unerwartete KN5-Hierarchie")
    def start(m):
        off = m["vertex_offset"] - 20 - len(m["name"].encode())
        if struct.unpack_from("<I",raw,off)[0] != 2:
            raise ValueError("KN5-Netz")
        return off
    count_pos = start(meshes[0]) - 69
    if struct.unpack_from("<I",raw,count_pos)[0] != len(meshes):
        raise ValueError("KN5-Knotenanzahl")
    empty = 0
    removed = []
    for j in reversed(range(len(meshes))):
        m = meshes[j]
        if not relevant(m):
            continue
        cut, xy, _ = selection(m,water,2.)
        if not len(cut):
            continue
        removed.extend(xy)
        ids = np.delete(m["i"],cut,axis=0)
        first = m["vertex_offset"] - 4
        last = first + 8 + m["v"].nbytes + m["i"].nbytes
        if not len(ids):
            if last + 33 != start(meshes[j+1]):
                raise ValueError("KN5-Grenze")
            del raw[start(m):last+33]
            empty += 1
        else:
            keep, new = np.unique(ids.ravel(), return_inverse=True)
            data = struct.pack("<I",len(keep)) + m["v"][keep].tobytes()
            data += struct.pack("<I",ids.size) + new.astype("<u2").tobytes()
            raw[first:last] = data
    centers, n = np.unique(removed,axis=0,return_counts=True)
    if len(centers) != 386 or not (n == 8).all() or empty != 1:
        raise ValueError("Abweichende Baumstandorte")
    struct.pack_into("<I", raw, count_pos, len(meshes)-empty)
    with dst.open("xb") as f:
        f.write(raw)
    check = k.read(dst)[2]
    if sum(len(selection(m, water, 2.)[0]) for m in check if relevant(m)) != 0:
        raise ValueError("Restbestand im Wasser")
    assert sum(len(m['i']) for m in meshes) - sum(len(m['i']) for m in check) == len(centers)*8
    return centers
