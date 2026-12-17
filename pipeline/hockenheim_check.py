"""Prüft das ausgelieferte KN5 und beide binären AC-KI-Linien unabhängig vom Export."""
import struct
import numpy as np
from shapely.geometry import Point
from audit_neckar import surface, height
from config import ORIGIN_E, ORIGIN_N
from hockenheim_gp import OUT,LID,TRACK,Terrain
from kn5_read import read

root=OUT/'package'
_,mats,meshes,_=read(root/'hockenheim_course.kn5')
_,_,_,nodes=read(root/'hockenheim_logic.kn5')
dummies=dict(nodes)
assert len(nodes)==len(dummies)
for m in meshes:
    assert np.isfinite(m['v']).all() and m['i'].max()<len(m['v'])
terrain=Terrain()
for m in meshes:
    m['v']=m['v'].astype(float)
for mode,prefix,node in [('fast','1ROAD_hhr_c','AC_START_'),('pit','1ROAD_hhr_service','AC_PIT_')]:
    raw=(root/LID/'ai'/f'{mode}_lane.ai').read_bytes()
    ver,n,_,_=struct.unpack_from('<4i',raw)
    assert ver==7 and len(raw)==24+92*n and struct.unpack_from('<i',raw,16+20*n)[0]==n
    v=np.ndarray((n,3),'<f4',raw,16,strides=(20,4)).astype(float)
    xy=np.column_stack((v[:,0]+ORIGIN_E,ORIGIN_N-v[:,2]))
    road=surface(meshes,mats,lambda m,_:m['name'].startswith(prefix),(*xy.min(0)-20,*xy.max(0)+20))
    def level(p):
        z=height(road,Point(p))
        assert z is not None, f'Keine Fahrbahn bei {p}'
        return z
    dz=np.array([level(p) for p in xy])-100-v[:,1]
    assert max(abs(dz))<.025
    clearance=v[:,1]+100-terrain.heights(xy)
    assert clearance.min()>-.025
    for i in range(20):
        mat=dummies[node+str(i)]
        x,y,z=mat[3,:3]
        spawn=np.array([x+ORIGIN_E,ORIGIN_N-z])
        assert .1<y+100-level(spawn)<.3
        nearest=np.argmin(np.linalg.norm(xy-spawn,axis=1))
        f=v[(nearest+1)%n]-v[nearest]
        assert f@mat[2,:3]/np.linalg.norm(f)>.98
    print(mode,n,'Punkte; max. Abstand KI/Fahrbahn',round(max(abs(dz)),4),'m; Bodenfreiheit',np.round(np.percentile(clearance,[0,50,100]),2))
    if mode=='fast':
        gap=np.linalg.norm(v[0]-v[-1]);assert 1<gap<2
        for i in range(3):
            a,b=[dummies[f'AC_TIME_{i}_{side}'][3,:3] for side in ('L','R')]
            assert 20<np.linalg.norm(b-a)<25 and np.linalg.norm(v-(a+b)/2,axis=1).min()<1
for line in (root/f'models_{LID}.ini').read_text().splitlines():
    if line.startswith('FILE='):
        assert (root/line[5:]).is_file() or (TRACK/line[5:]).is_file()
print('Startplätze, Ausrichtung, Zeitmesslinien, Rundenschluss und Modellreferenzen OK')
