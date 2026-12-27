"""L536, sechs optische Abschlussprofile für den freigegebenen P38-Tunnel."""
from pathlib import Path
import struct
import numpy as np
import kn5_read as k

def add_profiles(src: Path, dst: Path):
    data=bytearray(src.read_bytes())
    meshes={m['name']:m for m in k.read(src)[2]}
    name='1WALL_portal_c0_lokal_9'
    portal=meshes[name if name in meshes else '1WALL_portal_c0']
    # Die letzten 24 Eckpunkte sind in beiden P38-Bauwegen die Flügel aus Edge.finish.
    p=portal['v'][-24:,:3].astype(float)
    cut=meshes['1WALL_cut_c10']['v'][:,:3].astype(float)
    wall=meshes['1WALL_tunnel_c11_m0']['v'][:,:3].astype(float)
    m=meshes['tunnel_ceiling_c11_m0']
    eye=np.array([1393.8764,59.91,-11424.2968])
    verts=[]
    ids=[]
    def unit(v):
        return v/np.linalg.norm(v)
    def face(a,b,c,d):
        tangent=unit((b-a)*[1,0,1])
        n=unit(np.cross(tangent,[0,1,0]))
        if n@(eye-a)<0:n=-n
        j=len(verts)+len(m['v'])
        width=np.linalg.norm((b-a)*[1,0,1])
        for q,u in [(a,0),(b,width),(c,width),(d,0)]:
            verts.append([*q,*n,.33+u/3,(q[1]-58.)/3,*tangent])
        for tri in [(j,j+1,j+2),(j,j+2,j+3)]:
            ids.extend([tri,tri[::-1]])
    def reveal(a,b,c,d):
        width=np.linalg.norm((a-b)[[0,2]])
        if not .028<width<.1:raise ValueError('L536 Spaltbreite')
        normal=unit(np.cross(b-a,[0,1,0]))
        if normal@(eye-a)<0:normal=-normal
        mid=(a+b)/2+normal*.006
        tip=(c+d)/2+normal*.006
        face(a,mid,tip,d)
        face(mid,b,c,tip)
    reveal(p[0],cut[0],cut[3],p[3])
    reveal(p[13],cut[6],cut[9],p[14])
    reveal(p[1],wall[3025],wall[3042],p[2])
    reveal(p[12],wall[3076],wall[3059],p[15])
    reveal(p[5],cut[2],cut[5],p[6])
    reveal(p[16],cut[8],cut[11],p[19])
    v=np.vstack((m['v'],verts)).astype('<f4')
    i=np.vstack((m['i'],ids)).astype('<u2')
    if not (len(v)<65000 and len(i)<60000 and np.isfinite(v).all() and i.max()<len(v)):
        raise ValueError('L536 KN5-Grenzen')
    if np.linalg.norm(v[len(m['v']):,:3]-m['center'],axis=1).max()+.01>m['radius']:
        raise ValueError('L536 Radius')
    pos=m['vertex_offset']
    end=pos+m['v'].nbytes+4+m['i'].nbytes
    data[pos-4:end]=struct.pack('<I',len(v))+v.tobytes()+struct.pack('<I',i.size)+i.tobytes()
    with dst.open('xb') as fp:
        fp.write(data)