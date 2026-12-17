"""Fehlende erkannte Bäume am Königstuhl ohne Duplikate ergänzen."""
import numpy as np
import shapely
from scipy.spatial import cKDTree
import build_trees
import trees
from config import AC_ROOT, BUILD, OSM_DIR, ORIGIN_E, ORIGIN_N, TRACK_NAME
from kn5 import KN5
from kn5_read import read


def main():
    track=AC_ROOT/'content/tracks'/TRACK_NAME
    _,_,meshes,_=read(track/'trees.kn5')
    nearby=[m['v'][:,:3] for m in meshes if m['name'].startswith('trees_479_5472')]
    if not nearby:
        raise RuntimeError('Bestehende Baumdaten im Pilotgebiet fehlen')
    points=np.concatenate(nearby)
    existing=cKDTree(points[:,[0,2]])
    areas=[]
    for name in ('koenigstuhl_paved.wkb','paved_extra.wkb'):
        f=OSM_DIR/name
        if f.exists():areas.append(shapely.from_wkb(f.read_bytes()))
    zone=shapely.box(478950,5471950,481050,5474050)
    pavement=shapely.union_all([g.intersection(zone) for g in areas]).buffer(4) if areas else shapely.Polygon()
    shapely.prepare(pavement)
    build_trees._init()
    k=KN5('roadside_trees')
    trees.material(k)
    count=0
    for tile in ((479,5472),(480,5472),(479,5473),(480,5473)):
        _,geometry=build_trees._tile(tile)
        if geometry is None:continue
        v,indices,n,uv,total=geometry
        # Pro Baum zwei Kreuzkarten mit jeweils vier Vertices und acht Dreiecken.
        centers=v.reshape(-1,8,3)[:,:4,:][:,:,[0,2]].mean(1)
        dist,_=existing.query(centers)
        utm=np.column_stack((centers[:,0]+ORIGIN_E,ORIGIN_N-centers[:,1]))
        keep=(dist>8)&~shapely.contains_xy(pavement,utm[:,0],utm[:,1])
        selected=np.flatnonzero(keep)
        if not len(selected):continue
        vertices=(selected[:,None]*8+np.arange(8)).ravel()
        tri=indices.reshape(total,8,3)[selected].copy()
        tri-=selected[:,None,None]*8
        tri+=(np.arange(len(selected))*8)[:,None,None]
        k.add_mesh(f'roadside_trees_{tile[0]}_{tile[1]}',v[vertices],tri.reshape(-1,3),
                   'trees',normals=n[vertices],uv=uv[vertices],lod_out=750,
                   cast_shadows=False,group='roadside_trees')
        print(tile,'erkannte Standorte',total,'ergänzt',len(selected))
        count+=len(selected)
    if not count:raise RuntimeError('Keine fehlenden Baumstandorte')
    out=BUILD/'roadside_grass'/'roadside_trees.kn5'
    k.write(out)
    print('Insgesamt',count,'Bäume ->',out)


if __name__=='__main__':main()
