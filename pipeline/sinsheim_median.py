"""Remove isolated DGM peaks between the two closely spaced A6 carriageways at Sinsheim."""
from functools import lru_cache
import pickle

import numpy as np
import shapely

from config import DATA
from roads import load_roads
from shapely.ops import substring

# Sonderfall nur noch, wenn median_flat.LINEAR aus ist (median_flat überschrieb das Ergebnis ohnehin
# bei Lücke < 7 m mit Gewicht 1). Wieder an: ACTIVE = True.
import median_flat as _mf
ACTIVE = not _mf.LINEAR
WAYS = (434868390, 911560543)
BLOCKS = ((487,5454), (489,5454))


@lru_cache(maxsize=2)
def profiles(extend=False):
    roads = {r["id"]: r for r in load_roads() if r["id"] in (*WAYS,306549995,1454869343)}
    with (DATA/"chain_profiles.pkl").open("rb") as f:
        ways = pickle.load(f)["ways"]
    result = []
    for key in WAYS:
        _, xy, z, _ = ways[key]
        line = shapely.LineString(xy)
        st = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        center=roads[key]["line"]
        if extend:
            other=306549995 if key==WAYS[0] else 1454869343
            before=key==WAYS[0]
            def join(main,extra):
                cut=substring(extra,max(0,extra.length-35),extra.length) if before else substring(extra,0,min(35,extra.length))
                parts=(cut,main) if before else (main,cut)
                return shapely.LineString(list(parts[0].coords)+list(parts[1].coords)[1:])
            center=join(center,roads[other]["line"])
            _,extra_xy,extra_z,_=ways[other]
            extra=shapely.LineString(extra_xy)
            line=join(line,extra)
            ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(extra_xy,axis=0),axis=1))]
            if before:
                mask=(ss>ss[-1]-35)&(ss<ss[-1])
                z=np.r_[np.interp(ss[-1]-35,ss,extra_z),extra_z[mask],z]
            else:
                z=np.r_[z,extra_z[(ss>0)&(ss<35)],np.interp(35,ss,extra_z)]
            st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line.coords,axis=0),axis=1))]
        result.append((center,roads[key]["w"]/2,line,st,z))
    return result


def limit_peaks(xy, heights, eligible):
    """Return lowered heights only inside the median, preserving asphalt and its shared vertices."""
    bounds = (xy[:,0]>488535)&(xy[:,0]<489145)&(xy[:,1]>5455360)&(xy[:,1]<5455735)
    idx = np.flatnonzero(bounds & eligible)
    result = heights.copy()
    if not len(idx):
        return result
    q = shapely.points(xy[idx])
    distance, level = [], []
    for center,radius,axis,st,z in profiles(True):
        distance.append(shapely.distance(center,q)-radius)
        level.append(np.interp(shapely.line_locate_point(axis,q),st,z))
    d0,d1 = distance
    gap = d0+d1
    axis = profiles(True)[0][0]
    s = shapely.line_locate_point(axis,q)
    # Only the narrow space between the edges. Fade into the untouched ends.
    inside = (d0>.015)&(d1>.015)&(gap<5)&(gap>.04)
    weight = np.clip(np.minimum(s,axis.length-s)/12,0,1)
    edge_height = (level[0]*d1+level[1]*d0)/np.maximum(.04,gap)
    crown = .035*np.clip(2*np.minimum(d0,d1)/np.maximum(.04,gap),0,1)
    delta = np.maximum(heights[idx]-edge_height-crown,0)
    result[idx] -= np.where(inside,delta*weight,0)
    return result
