import sys,json,pickle
from pathlib import Path
sys.path.insert(0,'pipeline')
import numpy as np
import shapely as sh
import roads,config,kn5_read,kn5
from paket10_feld import surface
from paket10_acker import ORIGIN
W=Path('build/paket11')
T=config.AC_ROOT/"content"/"tracks"/config.TRACK_NAME

from paket11_fenster import digest,array,D,LIGHTS
import fensterlicht as fl
from scipy.spatial import cKDTree

def walls(file):
    # Nur die Vertices und Indizes von Wohnwänden dürfen sich ändern.
    _,mats,old,_=kn5_read.read(T/file)
    _,_,new,_=kn5_read.read(D/file)
    assert len(old)==len(new)
    prior=(T/file).read_bytes()
    after=(D/file).read_bytes()
    start1=start2=0
    selected=[]
    for a,b in zip(old,new):
        assert a['name']==b['name']
        if not (a['name'].startswith('walls') and mats[a['mat']]['name'].startswith('fac_res_')):continue
        if np.array_equal(a['v'],b['v']) and np.array_equal(a['i'],b['i']):continue
        assert prior[start1:a['vertex_offset']-4]==after[start2:b['vertex_offset']-4]
        start1=a['vertex_offset']+a['v'].nbytes+4+a['i'].nbytes
        start2=b['vertex_offset']+b['v'].nbytes+4+b['i'].nbytes
        assert np.isfinite(b['v']).all() and b['i'].max()<len(b['v'])
        t=a['v'][a['i'],:3].astype(float)
        f=b['v'][b['i']].astype(float)
        selected.append(f)
        def measures(t):
            c=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
            return np.linalg.norm(c,axis=1),c
        v,c=measures(t)
        z,d=measures(f[:,:,:3])
        assert abs(v.sum()-z.sum())<.09 and np.max(abs(c.sum(0)-d.sum(0)))<.09,(a['name'],v.sum()-z.sum())
        assert len(f)>=len(t)
        # Alle zusätzlichen Punkte müssen innerhalb der ursprünglichen Dreiecke liegen.
        pts=b['v'][:,:3].astype(float)
        pts=pts[cKDTree(a['v'][:,:3]).query(pts)[0]>0]
        if len(pts):
            tree=cKDTree(t.mean(axis=1))
            for p in pts:
                idx=np.array(tree.query_ball_point(p,75))
                idx=idx[v[idx]>1e-8]
                tri=t[idx]
                inv=np.linalg.inv(np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],c[idx]/v[idx,None]),axis=2))
                x,y,h=np.einsum('ijk,ik->ij',inv,p-tri[:,0]).T
                assert ((abs(h)<.001)&(x>-.003)&(y>-.003)&(x+y<1.003)).any(),p
    assert prior[start1:]==after[start2:]
    return np.concatenate(selected)

def compare(file,light):
    """Prüft bytegenau, dass außer Wand-UV bzw. Lichtpositionen nichts geändert wurde."""
    t,mats,ms,_=kn5_read.read(T/file)
    buf=bytearray((D/file).read_bytes())
    changed=[]
    for m in ms:
        a=m['v']
        b=array(buf,m)
        diff=(a!=b).any(axis=1)
        if not diff.any():continue
        if light:
            assert m['name'].startswith('fl_')
            ids=np.flatnonzero(diff)
            assert len(ids)%4==0 and (np.diff(ids.reshape(-1,4),axis=1)==1).all()
            changed.append(b[ids].copy().reshape(-1,4,11))
            b[diff,:3]=a[diff,:3]
        else:
            assert m['name'].startswith('walls') and mats[m['mat']]['name'].startswith("fac_res_")
            changed.append(b[m['i'][diff[m['i']].any(axis=1)]].copy())
            b[diff,6:8]=a[diff,6:8]
    import hashlib
    assert hashlib.sha256(buf).hexdigest()==digest(T/file)
    return np.concatenate(changed).astype(float)

def main():
    report=json.loads((D/'manifest.json').read_text())
    faces=np.concatenate([walls(f) for f in report['blocks']])
    q=compare(LIGHTS[0],True)
    check=compare(LIGHTS[1],True)
    assert np.array_equal(q,check)
    assert len(q)==sum(row['leuchten'] for row in report['blocks'].values())
    # Prüfe für jede Ecke Licht -> 10 cm zurück auf Wand -> UV der überdeckten
    # Dreiecksfläche -> Bruchteil im Fassadenatlas. Keine Übernahme der Baudaten.
    a=faces[:,0,:3]
    ab=faces[:,1,:3]-a
    ac=faces[:,2,:3]-a
    n=faces[:,0,3:6]
    mat=np.stack((ab,ac,n),axis=2)
    ok=np.abs(np.linalg.det(mat))>1.e-7
    faces,a,n,mat=faces[ok],a[ok],n[ok],mat[ok]
    inv=np.linalg.inv(mat)
    deltas=faces[:,1:,6:8]-faces[:,0:1,6:8]
    tree=cKDTree(faces[:,:,:3].mean(axis=1))
    errors=[]
    for i,quad in enumerate(q):
        for v in quad:
            pt=v[:3]-fl.ABSTAND*v[3:6]
            ids=np.array(tree.query_ball_point(pt,70))
            bary=np.einsum('ijk,ik->ij',inv[ids],pt-a[ids])
            u,vv,d=bary.T
            ok=(u>=-.001)&(vv>=-.001)&(u+vv<=1.001)&(np.abs(d)<.003)&(n[ids]@v[3:6]>.999)
            assert ok.any(),(i,pt)
            uv=faces[ids[ok],0,6:8]+np.einsum('ij,ijk->ik',bary[ok,:2],deltas[ids[ok]])
            dif=uv-v[6:8]*[fl.ATLAS,1]
            err=np.min(np.max(abs(dif-np.round(dif)),axis=1))
            assert err<.002,(i,err,pt)
            errors.append(err)
    print('Leuchtfenster pro Layout',len(q),'geprüfte Ecken',len(errors),'max. UV-Fehler',max(errors))
    print('Nur Wohnwandnetze und Lichtpositionen geändert, beide Varianten deckungsgleich.')
    result=dict(lichter=len(q),ecken=len(errors),max_uv=float(max(errors)),hashes=report['hashes'])
    (D/'kontrolle.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
