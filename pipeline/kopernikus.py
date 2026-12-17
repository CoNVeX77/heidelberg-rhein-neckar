"""Join the short Kopernikusstraße driveway to its through road at the shared OSM node."""
import numpy as np
import shapely

import roads


def join_driveway(network):
    ids = {r["id"]:r for r in network if r["id"] in (1271289924,1348807465)}
    if len(ids) != 2:
        return
    drive, street = ids[1271289924], ids[1348807465]
    shared = set(drive["nodes"]) & set(street["nodes"])
    if len(shared) != 1 or drive["line"].length > 8:
        return
    node = shared.pop()
    if node not in (drive["nodes"][0], drive["nodes"][-1]):
        return
    end = 0 if drive["nodes"][0] == node else -1
    axis, height = roads.road_profile(street)
    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(axis,axis=0),axis=1))]
    station = shapely.LineString(axis).project(shapely.Point(drive["xy"][end]))
    level = np.interp(station,distance,height)
    xy, z = roads.road_profile(drive)
    roads._PROFILES[drive["id"]] = (xy, z + (level-z[end]))
