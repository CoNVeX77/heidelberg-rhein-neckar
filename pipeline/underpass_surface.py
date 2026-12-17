"""Keep the lower road on its profile where embankment and underpass overlap in plan."""
import numpy as np
import shapely
from roads import road_profile


def pavement_edges(candidates, tile):
    # Keep triangles on the lower carriageway from sharing high embankment
    # vertices. Its footprint otherwise disappears in the union of both roads.
    edges = []
    for r in candidates:
        if r["id"] in (1091372751, 1057422303):
            line = r["line"].buffer(r["w"]/2+0.25).boundary.intersection(tile)
            if not line.is_empty:
                edges.append(line)
    return edges


def lower_road(candidates, original):
    targets = [r for r in candidates if r["id"] in (1091372751, 1057422303)]
    if not targets:
        return original
    records = []
    for r in targets:
        axis, z = road_profile(r)
        line = shapely.LineString(axis)
        st = np.r_[0,np.cumsum(np.linalg.norm(np.diff(axis,axis=0),axis=1))]
        records.append((line,st,z,r["w"]/2))

    def surface(x,y):
        out = original(x,y)
        for line,st,height,half in records:
            x0,y0,x1,y1 = line.bounds
            pad = half+2
            idx = np.flatnonzero((x>x0-pad)&(x<x1+pad)&(y>y0-pad)&(y<y1+pad))
            if not len(idx):
                continue
            pts = shapely.points(x[idx],y[idx])
            dist = shapely.distance(pts,line)
            weight = np.clip((pad-dist)/1.7,0,1)
            level = np.interp(shapely.line_locate_point(line,pts),st,height)
            out[idx] -= weight * np.maximum(out[idx]-level,0)
        return out
    return surface
