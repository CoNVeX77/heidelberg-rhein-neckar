"""P11: zusammenhängende Wohnwände und zugehörige Leuchtflächen gemeinsam einpassen.
Nur Kopien in build/paket11/fenster. Erst danach paket11_fassaden.py ausführen.
"""
from pathlib import Path
import numpy as np
import shapely as sh
from types import SimpleNamespace
W=Path('.')
T=Path('basis')
ORIGIN_E,ORIGIN_N=476000,5469000
ORIGIN=np.array([ORIGIN_E,ORIGIN_N])
fl=SimpleNamespace(ATLAS=4,ABSTAND=.1)
STREETS=[('Bergheim',475,5472,'Bergheimer Straße'),
         ('Neuenheim',477,5472,'Ladenburger Straße'),
         ('Handschuhsheim',477,5474,'Handschuhsheimer Landstraße')]


def surface(meshes, prefix, clip):
    parts = []
    for m in meshes:
        if not m["name"].startswith(prefix):
            continue
        pts = m["v"][:, :3].astype(float)
        pts[:, 0] += ORIGIN_E
        pts[:, 2] = ORIGIN_N - pts[:, 2]
        tri = pts[m["i"]]
        polys = sh.polygons(tri[:, :, [0, 2]])
        use = sh.intersects(polys, clip) & (sh.area(polys) > .001)
        parts.append(tri[use])
    return np.concatenate(parts)



def lines(rs,label,bb):
    seg=[r['line'].intersection(bb) for r in rs if not (r['bridge'] or r['tunnel'])
         and label in (r['name'],r['ref']) and r['line'].intersects(bb)]
    return [s for s in sh.get_parts(sh.line_merge(sh.union_all(seg))) if s.length>90]


import paket11_giebel as g
import hashlib, json, pickle, re
from collections import Counter
import numpy as np
import shapely as sh
import kn5_read as k

from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

D=W/'fenster'
LIGHTS=['fensterlicht.kn5','fensterlicht_heidelberg.kn5']
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def array(buf,m):
    return np.ndarray(m['v'].shape,dtype='<f4',buffer=buf,offset=m['vertex_offset'])

def patch(site,rs,lights,changes):
    tag,x,y,road=site
    file=f'block_{x}_{y}.kn5'
    _,mats,ms,_=k.read(T/file)
    buf=bytearray((T/file).read_bytes())
    # Nur die Wohnfenster der richtigen Lichtnetze berücksichtigen.
    points=[]; keys=[]
    tail=None
    for m in lights:
        if not re.fullmatch(fr'fl_[abc]_{x}_{y}(_\d+)?',m['name']):continue
        v=m['v']
        # Ein geteiltes KN5-Netz kann in der Mitte eines Lichtquads enden.
        start=3 if len(v)%4 and m['name'].endswith('_1') else 0
        stop=len(v)-(len(v)-start)%4
        if start:
            assert tail is not None and np.array_equal(tail[[0,2]],v[:2])
            if v[0,6]<1/fl.ATLAS:
                points.append(np.vstack([tail,v[2]])[None].astype(float))
                keys.append(('split',0))
            tail=None
        if stop<len(v):tail=v[stop:]
        q=v[start:stop].reshape(-1,4,11)
        ii=np.flatnonzero(q[:,0,6]<1/fl.ATLAS)
        points.append(q[ii].astype(float))
        keys.extend((m['name'],start+4*int(i)) for i in ii)
    assert tail is None
    q=np.concatenate(points)
    normal=q[:,0,3:6]
    glass=q[:,:,:3]-normal[:,None,:]*fl.ABSTAND
    center=glass.mean(axis=1)
    tree=cKDTree(center)
    ln=max(lines(rs,road,sh.box(x*1000+12,y*1000+12,x*1000+1988,y*1000+1988)),key=lambda l:l.length)
    roads=surface(ms,('1ROAD_block','1ROAD_trk'),ln.buffer(34))
    street=sh.STRtree(sh.polygons(roads[:,:,[0,2]]))
    cnt=Counter()
    modified={}
    probes=[]
    for m in ms:
        if not m['name'].startswith('walls') or not mats[m['mat']]['name'].startswith('fac_res_') or not m['renderable']:continue
        faces=m['i']
        if len(np.unique(faces))!=faces.size:continue
        v=m['v'].astype(float)
        vv=array(buf,m)
        tri=v[faces]
        mid=tri[:,:,:3].mean(axis=1)[:,[0,2]]*[1,-1]+ORIGIN
        # Benachbarte Dreiecke mit gleichem Normalenvektor und Geschossnullpunkt.
        # Ein Wandfeld reicht häufig über drei oder mehr Dreiecke bis zur Traufe.
        parents={}
        joint={}
        def root(i):
            while parents[i]!=i:
                parents[i]=parents[parents[i]]
                i=parents[i]
            return i
        for i in np.flatnonzero(sh.distance(sh.points(mid),ln)<45):
            parents[i]=i
            a=tri[i]
            for pt in a:
                key=tuple(np.r_[pt[:3].round(3),pt[3:6].round(3),round(pt[1]+3*pt[7],3)])
                if key in joint:parents[root(i)]=root(joint[key])
                joint[key]=i
        groups={}
        for i in parents:groups.setdefault(root(i),[]).append(i)
        for ii in groups.values():
            if len(ii)<2:continue
            ids=faces[ii].ravel()
            wall=v[ids]
            n=wall[0,3:6]
            if abs(n[1])>.001 or np.max(abs(wall[:,3:6]-n))>.001:continue
            lo,hi=wall[:,:3].min(0),wall[:,:3].max(0)
            p=(lo+hi)*.5
            xy=p[[0,2]]*[1,-1]+ORIGIN
            pt=sh.Point(xy)
            to=np.array(ln.interpolate(ln.project(pt)).coords[0])-xy
            dist=np.linalg.norm(to)
            if not 3.7<dist<22 or to@(n[[0,2]]*[1,-1])<.82*dist:continue
            h=hi[1]-lo[1]
            uv=wall[:,6:8]
            u0,u1=uv[:,0].min(),uv[:,0].max()
            left=wall[uv[:,0].argmin(),:3].copy()
            left[1]=lo[1]
            axis=wall[uv[:,0].argmax(),:3]-left
            axis[1]=0
            width=np.linalg.norm(axis)
            if width<.25 or h<2.4 or width>60:continue
            axis/=width
            xx=(wall[:,:3]-left)@axis
            yy=wall[:,1]
            if np.max(abs(xx-(uv[:,0]-u0)*3))>.005:continue
            if np.max(abs((wall[:,:3]-left)@n))>.003:continue
            plane=sh.union_all(sh.polygons(np.stack([xx,yy],1).reshape(-1,3,2))).buffer(.002)
            base=(yy+uv[:,1]*3).mean()
            if np.max(abs(yy+uv[:,1]*3-base))>.003:continue
            road_y=roads[street.nearest(pt),:,1].mean()
            # Obergeschosse über Geschäften behalten ihren Anschluss bei 4 m.
            if .9<base-lo[1]<2 and abs(base-road_y)<1.9:
                base=np.clip(road_y+.03,base-.65,base+1.25)
            high=hi[1]-base
            if high<2.5:continue
            rows=max(1,round(high/3))
            dy=high/rows
            special='hoehe' if not 2.56<=dy<=3.65 else None
            cols=round(width/3)
            if cols==0 and width>=1.5:cols=1
            if width<(1.82 if special else 1.92):cols=0
            dx=np.clip(width/max(cols,1),2.52,3.54)
            # Bei 4 m breiten Flächen eine Achse mittig statt zwei zu schmale.
            if cols and width<dx*(cols-.2):cols-=1
            if special and 1.82<=width<2.02:cols,dx=1,2.52
            if cols and (width/dx-cols)>.20:
                dx=width/(cols+.20)
            ustart=(cols-width/dx)/2
            if cols and (abs(ustart)>(.145 if special else .11) or dx>3.9):continue
            if cols:
                # Reserve über der obersten Fensterreihe, auch bei schiefer Traufe.
                if not plane.covers(sh.box((.245-ustart)*dx,base+.25*dy,
                                           (cols-.245-ustart)*dx,base+(rows-.19)*dy)):
                    special=special or 'giebel'
            idx=np.array(tree.query_ball_point(p,np.hypot(width,h)/2+.12),dtype=int)
            rel=center[idx]-left
            along=rel@axis
            hit=idx[(abs(rel@n)<.035)&(normal[idx]@n>.999)&(along>0)&(along<width)&(rel[:,1]>0)&(rel[:,1]<h)]
            if len(hit):hit=hit[sh.covers(plane,sh.points((center[hit]-left)@axis,center[hit,1]))]
            if any(keys[a] in changes or keys[a][0]=='split' for a in hit) or (not cols and len(hit)):continue
            if special:
                local=np.column_stack(((center[hit]-left)@axis,center[hit,1]-base))
                dy,slots=g.layout(plane,base,high,cols,dx,ustart,hit,local)
                cnt[special+'_korrigiert']+=1
                probes.append(dict(pos=p.tolist(),n=n.tolist(),typ=special,hoehe=float(high),anzahl=len(slots),lichter=len(hit),breite=float(width),base=float(base)))
            else:slots=[(c,r) for c in range(cols) for r in range(rows)]
            newu=ustart+xx/dx if cols else .04+.04*xx/width
            newv=(base-yy)/dy
            # Reale alte Leuchten der nächstgelegenen vollständigen Öffnung
            # zuordnen. Mehrfachbelegung oder zweifelhafte Zuordnung auslassen.
            updates={}
            targets={}
            if len(hit):
                # Verteile vorhandene Lichter eindeutig auf die nächstgelegenen
                # Fenster, auch wenn am oberen Dachrand ein Geschoss wegfällt.
                cells=np.array(slots)
                old=np.column_stack(((center[hit]-left)@axis/dx+ustart-.5,
                                     (center[hit,1]-base)/dy-.53))
                costs=np.sum((old[:,None,:]-cells[None,:,:])**2,axis=2)
                src,dst=linear_sum_assignment(costs)
                if len(src)<len(hit) or (not special and costs[src,dst].max()>1.55):
                    cnt['licht_ausgelassen']+=1
                    continue
                targets=dict(zip(hit[src],cells[dst]))
            for a,(col,row) in targets.items():
                u=q[a,:,6]*fl.ATLAS
                vglass=q[a,:,7]
                dest=left+(col+u-ustart)[:,None]*dx*axis+n*fl.ABSTAND
                dest[:,1]=base+(row+1-vglass)*dy
                dest=dest.astype('f4')
                assert np.max(abs((dest-left)@n-fl.ABSTAND))<.002
                assert np.max(abs((dest-left)@axis/dx+ustart-col-u))<.002
                assert np.max(abs((base-dest[:,1])/dy+row+1-vglass))<.002
                updates[keys[a]]=dest
            assert len(updates)==len(hit)
            vv[ids,6]=newu
            vv[ids,7]=newv
            if special and cols:
                delete,parts=modified.setdefault(m['name'],([],[]))
                delete.extend(ii)
                parts.append(g.cells(vv[ids].astype(float).reshape(-1,3,11),set(slots),cols))
            changes.update(updates)
            cnt['waende']+=1
            cnt['leuchten']+=len(hit)
            cnt['fenster']+=len(slots)
            cnt['schmale_pfeiler']+=int(cols==0)
            cnt['seitlich_angeschnitten_vorher']+=int(.31<u0%1<.69)+int(.31<u1%1<.69)
            cnt['dach_angeschnitten_vorher']+=int(.22<uv[:,1].min()%1<.70)
    assert cnt['leuchten'] and cnt['waende']
    del vv
    (D/file).write_bytes(g.pack(buf,ms,modified))
    (D/(tag+'.json')).write_text(json.dumps(probes))
    print(tag,cnt)
    return file,dict(cnt)

def main():
    D.mkdir(exist_ok=True)
    (D/'manifest.json').unlink(missing_ok=True)
    rs=pickle.loads((W/'roads.pkl').read_bytes())
    lights=k.read(T/LIGHTS[0])[2]
    changes={}
    blocks=dict(patch(s,rs,lights,changes) for s in STREETS)
    used={m['name']:m for m in lights if m['name'] in {a for a,_ in changes}}
    del lights
    for name in LIGHTS:
        meshes={m['name']:m for m in k.read(T/name)[2] if m['name'] in used}
        buf=bytearray((T/name).read_bytes())
        for key,m in used.items():assert np.array_equal(m['v'],meshes[key]['v'])
        for (key,i),dest in changes.items():
            array(buf,meshes[key])[i:i+4,:3]=dest
        (D/name).write_bytes(buf)
        del buf
        check={m['name']:m for m in k.read(D/name)[2] if m['name'] in used}
        for (key,i),dest in changes.items():
            assert np.array_equal(check[key]['v'][i:i+4,:3],dest)
        print(name,len(changes))
    files={f:[digest(T/f),digest(D/f)] for f in [*blocks,*LIGHTS]}
    (D/'manifest.json').write_text(json.dumps(dict(blocks=blocks,hashes=files),indent=2))

