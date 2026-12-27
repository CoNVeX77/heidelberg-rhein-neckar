"""P38. Lokale Anschlüsse nach dem P36/P37-Export. Keine zusätzlichen Netze."""
import hashlib
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
import kn5_read as k

sites=[('465_5462',466677,5463698,107.53,-.897,.439),('475_5484',475115,5484479,110.84,1,0),('467_5466',467552,5466175,110.21,.319,-.947),('493_5452',493260,5452935,172.88,.772,-.639),('477_5480',477286,5480474,155.7,.893,-.466),('477_5480',477399,5480421,158.86,.911,-.428),('463_5476',464575,5477020,100,-.6282,-.7781)]
def local(m,j):
 _,x,y,h,u,r=sites[j]
 X,Z,Y=m['v'][:,:3].astype(float).T
 X=X+476000-x; Y=5469000-Y-y
 return np.stack((u*X+r*Y,u*Y-r*X,Z+100-h),axis=1)

def require(test, detail):
    if not test:
        raise ValueError(f"P38: {detail}")


class Edge:
    """Kleine Betonverkleidung im vorhandenen Brückennetz ohne eigene Kollision."""
    def __init__(self,index):
        from hd_bruecken37 import Concrete
        self.shape=Concrete("B36")
        _,x,y,z,u,r=sites[index]
        self.shape.origin=np.array([x-476000,z-100,5469000-y])
        self.shape.axes=np.array([[u,0,-r],[-r,0,-u],[0,1,0]])

    def finish(self,mesh):
        ids=np.asarray(self.shape.faces)+len(mesh["v"])
        mesh["v"]=np.vstack((mesh["v"],self.shape.vertices))
        mesh["i"]=np.vstack((mesh["i"],ids))


def cheeks(meshes):
    edge=Edge(0)
    # Flügel enden bei der Deckunterseite. Kein Pfeiler im unteren Gehweg.
    for side,t in [(-1,-6.30),(1,7.26)]:
        edge.shape.strip([(-4.3,t-side*2.35,-1.34,-.105),
                          (-2.45,t,-1.36,-.066),(.53,t,-1.29,-.008)],
                         -side,.32,.022)
        edge.shape.strip([(-3.9,t-side*2.18,-1.22,-.13, .33),
                          (-2.42,t-side*.26,-1.31,-.084,2.88),
                          (.54,t-side*.26,-1.27,-.036,2.88)],
                         -side,.33,.023)
        # Zurückgesetzte Auflager auf der Böschung vor dem ersten Gleis.
        edge.shape.strip([(-3.85,t-side*2.15,-3.18,-.94),
                          (-2.32,t-side*.48,-4.32,-1.02),
                          (-.12,t-side*.48,-5.24,-1.08)],-side,.64,.035)
    edge.finish(meshes['bridge_block_465_5462_c0'])


def foot_support(meshes):
    edge=Edge(6)
    edge.shape.strip([(-4.40,-3.65,-4.95,-.75),(-2.2,-3.48,-3.83,-.54),
                      (0,-3.34,-2.16,-.29),(2.6,-3.50,-1.11,-.02),
                      (5.0,-3.86,-.59,.18),(7.5,-4.41,-.09,.34)],1,1.35)
    edge.finish(meshes['bridge_block_463_5476_c0'])


def bridge(meshes):
    cheeks(meshes)
    # Die Böschung endet an der Unterseite der Brücke. Unterführung unverändert.
    m = meshes['1WALL_canopy_block_465_5462_c2_m0']
    p = local(m, 0)
    top = np.array([1099, 1105, 1114, 1119, 1120])
    require(np.max(abs(p[top,2])) < .04 and np.max(abs(p[top,0])) < 1, 'B39 Böschung')
    m['v'][top,1] = 6.248
    # Den bisherigen Zickzack zwischen Straße und Platte durch eine gerade Kante
    # ersetzen. Die beiden inneren Punkte an den vorhandenen Querschnitt anbinden.
    a = meshes['1ROAD_trk_block_465_5462_c0_m0']
    b = meshes['1ROAD_br_block_465_5462_c0']
    pa, pb = local(a,0), local(b,0)
    require(abs(pb[75,0]-.51)<.01 and abs(pa[5226,1]-.469)<.01, 'B39 Deck')
    for i in [3952, 5226, 3953]:
        t = (pa[i,1]-pb[75,1])/(pb[93,1]-pb[75,1])
        a['v'][i,:3] = (1-t)*b['v'][75,:3]+t*b['v'][93,:3]
    for i in [5670,5671]:
        t=(pa[i,0]-pa[3951,0])/(pa[5226,0]-pa[3951,0])
        a['v'][i,1]=(1-t)*a['v'][3951,1]+t*b['v'][75,1]
    # Zwei fehlende Asphalt-Dreiecke bis zur neuen Kante ergänzen.
    add = np.array([[3952,5670,5226],[5226,5671,3953]])
    tri = a['v'][add,:3]
    rev = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]<0
    add[rev] = add[rev,::-1]
    a['i'] = np.vstack([a['i'],add])
    b['v'][[98,99],:3] = b['v'][[75,93],:3]
    # Übergangsplatte nur an den Seiten fortführen, kein doppelter Fahrbelag.
    ids = np.array([3952,3951,3953,3954])
    ext = a['v'][np.r_[ids,5226]].copy()
    # Gleiche Teilung auf beiden Seiten, sonst entstehen durch die Float32-
    # Rundung am Weltkoordinatenrand sehr schmale Spalten.
    for j in [0,2,4]:
        t = (pa[[3952,3951,3953,3954,5226][j],1]-pb[75,1])/(pb[93,1]-pb[75,1])
        ext[j,3:] = (1-t)*b['v'][75,3:]+t*b['v'][93,3:]
    old = b['i']
    keep = ~np.isin(old,[98,99,100,101]).any(1)
    require(keep.sum()==len(old)-2,'B39 Übergangsplatte')
    i = len(b['v'])
    b['v'] = np.vstack([b['v'],ext])
    sides = np.array([[99,100,i+1],[99,i+1,i],[98,i+2,i+3],[98,i+3,101]])
    tri = b['v'][sides,:3]
    rev = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]<0
    sides[rev]=sides[rev,::-1]
    fan=(old==[74,93,75]).all(1)
    require(fan.sum()==1,'B39 Deckdreieck')
    edge=[93,i,i+4,i+2,75]
    b['i']=np.vstack([old[keep&~fan],sides,[[74,x,y] for x,y in zip(edge,edge[1:])]])


def rail(meshes):
    # Verlauf von Holm, Stützen und Kollisionskasten über die letzten vier Felder.
    for name in ['hw_guardrail_c52_m1','1WALL_hwrail_490_500_c0_m0']:
        m = meshes[name]
        s,t,h = local(m,2).T
        use = (s>-13.55)&(s<6.55)&(t>-6.7)&(t<-5.8)&(abs(h)<1.3)
        require(use.sum()>=16 and abs(s[use].max()-6.4)<.1,'A6 Holm')
        f=np.clip((s[use]+13.54)/19.92,0,1)
        ds=1.89*f
        dt=1.62*f*f*(3-2*f)
        m['v'][use,0] += .319*ds+.947*dt
        m['v'][use,2] += .947*ds-.319*dt


def verge(meshes):
    m=meshes['1GRASS_493_5452']
    s,t,z=local(m,3).T
    # Die originale Randlinie bleibt fest. Den 33-cm-Sprung außerhalb des
    # Asphalts an dieser Linie auslaufen lassen, zum Hang hin sanft ausblenden.
    line = np.arange(1965,1879,-1)
    require(np.all(np.diff(s[line])>=0),'A6 Randfolge')
    offset=np.interp(s,s[line],t[line])-t
    above=z-np.interp(s,s[line],z[line])
    f=np.clip((51-abs(s))/18,0,1)*np.clip((2.8-offset)/2.2,0,1)
    use=(offset>.015)&(above>.08)&(above<1)&(f>0)
    require(use[27731] and use.sum()<200,'A6 Bankett')
    m['v'][use,1]-=f[use]*np.maximum(0,above[use]-.085*offset[use])


def tunnel(meshes):
    # Querschnitte mit identischer Höhe, aber unterschiedlichen Tangenten
    # paarweise mitteln, einschließlich der Doppelvertices am Gewölbe.
    from scipy.spatial import cKDTree
    for name,count in [('1ROAD_tunnel_c11_m0',2),('1WALL_tunnel_c11_m0',4),
                       ('tunnel_ceiling_c11_m0',16),('1WALL_portal_c0_lokal_9',32)]:
        if name=='1WALL_portal_c0_lokal_9' and name not in meshes:
            name='1WALL_portal_c0'
        m=meshes[name]
        s,t,h=local(m,4).T
        ids=np.flatnonzero((s>.24)&(s<.7)&(abs(t)<7))
        require(len(ids)==2*count, name+' Tunnelring '+str(len(ids)))
        a,b=np.split(ids,2)
        pts=np.column_stack([t,h])
        dist,order=cKDTree(pts[b]).query(pts[a])
        require(dist.max()<.02, name+' Profil')
        dist2,back=cKDTree(pts[a]).query(pts[b])
        require(dist2.max()<.02, name+' Gegenprofil')
        q=m['v'][:,:3].copy()
        m['v'][a,:3]=(q[a]+q[b[order]])*.5
        m['v'][b,:3]=(q[b]+q[a[back]])*.5
    # Blendflächen am Ausgang: Die Einschnittwände waren an beiden Stirnseiten
    # offen und rund drei Meter kürzer als der Terrain-Ausschnitt.
    wing=Edge(5)
    cut=meshes['1WALL_cut_c10']
    cp=local(cut,5)
    require(len(cp)==12 and abs(cp[0,0]+.624)<.01,'L536 Einschnitt')
    for j,side,end,outer,high,mid,far in [
            (0,-1,-.033,-3.78,.93,(5.21,-2.87,.36),(7.04,-2.81,-.34)),
            (6,1,.104,5.59,1.04,(5.,4.69,.44),(6.69,4.73,-.34))]:
        a,b,c=cp[j:j+3]
        # An der äußeren Portalwand und dem vorhandenen Rand anschließen.
        wing.shape.face([(end,outer,-.80),a,cp[j+3],(end,outer,4.22)],(-1,0,0))
        cut['v'][j+5,1]=sites[5][3]-100+high
        lo=[c,(*mid[:2],-.83),(*far[:2],-.74)]
        hi=[(*c[:2],high),mid,far]
        for x in range(2):
            wing.shape.face([lo[x],lo[x+1],hi[x+1],hi[x]],(0,-side,0))
    key=next(key for key in ['1WALL_portal_c0_lokal_9','1WALL_portal_c0'] if key in meshes)
    wing.finish(meshes[key])
    # Die offene Straße beginnt 0,58 m innerhalb des Portals. Beide
    # Oberflächen im Überlappungsbereich auf das gleiche Längsprofil bringen.
    for name in ['1ROAD_tunnel_c11_m0','1WALL_tunnel_c11_m0']:
        m=meshes[name]
        s,t,h=local(m,5).T
        ids=(s>-10)&(s<.22)&(abs(t)<6)&(h<0)&(h>-1)
        f=np.clip((s[ids]+10)/9.4,0,1)
        lift=f*f*(3-2*f)*.061
        end=s[ids]>-1
        lift[end]=.0405
        m['v'][ids,1]+=lift


def footpath(meshes):
    foot_support(meshes)
    m=meshes['1ROAD_sw_block_463_5476_c0_m0']
    ids=[11761,13723,13727,13726,13725]
    p=local(m,6)
    require(np.max(abs(p[ids,0]-[-5.42,-4.52,-1.81,.68,3.17]))<.03,'B36 Gehweg')
    m['v'][ids,1]=[.04,.077,.185,.294,.40]


PATCH={'block_465_5462.kn5':bridge,'motorway_details.kn5':rail,
       'block_493_5452.kn5':verge,'tunnels.kn5':tunnel,'block_463_5476.kn5':footpath}

def build(src, dst):
    require(src.resolve()!=dst.resolve() and not dst.is_symlink(),'Ziel')
    meshes = k.read(src)[2]
    # In KN5 können mehrere Teilnetze gleich heißen. Nur das adressierte bearbeiten.
    edited = [dict(m,v=m['v'].copy()) for m in meshes]
    selected = {m['name']:m for m in edited}
    PATCH[src.name](selected)
    raw=bytearray(src.read_bytes())
    summary={}
    for m,new in zip(reversed(meshes),reversed(edited)):
        v,i=new['v'],new['i']
        if np.array_equal(v,m['v']) and np.array_equal(i,m['i']):
            continue
        require(np.isfinite(v).all() and len(v)<=65000 and len(i)<=60000 and
                0<=i.min() and i.max()<len(v),m['name'])
        count=len(m['v'])
        ids=np.r_[np.any(v[:count]!=m['v'],axis=1),np.ones(len(v)-count,dtype=bool)]
        radius=np.max(np.linalg.norm(v[ids,:3]-m['center'],axis=1))
        if radius>m['radius']+.001:
            require(m['name']=='1WALL_portal_c0_lokal_9' and radius-m['radius']<.18,'Sichtkugel')
            # Radius nach Material-ID, Ebene, beiden LOD-Grenzen und Mittelpunkt.
            offset=m['vertex_offset']+m['v'].nbytes+4+m['i'].nbytes+28
            require(struct.unpack_from('<f',raw,offset)[0]==m['radius'],'KN5 Radius')
            struct.pack_into('<f',raw,offset,radius+.005)
        tri=v[i[ids[i].any(1)],:3].astype(float)
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        require(np.all(np.linalg.norm(cross,axis=1)>1.e-7),'Entartet '+m['name'])
        summary[m['name']]=[int(ids.sum()),len(i)-len(m['i'])]
        pos=m['vertex_offset']
        end=pos+m['v'].nbytes+4+m['i'].nbytes
        raw[pos-4:end]=(struct.pack('<I',len(v))+v.astype('<f4').tobytes()+
                        struct.pack('<I',i.size)+i.astype('<u2').tobytes())
    require(summary,src.name)
    dst.write_bytes(raw)
    require(len(k.read(dst)[2])==len(meshes),src.name)
    return summary

CATALOG=Path(__file__).with_name('fahrbahn36')/'anschluss38.json'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


# P38P. Original-P38 und bereits nachgerüstete Exporte werden beide akzeptiert.
PORTAL_TARGETS = {
    "1615fb62ff7a7c68d385f0a6c049b036edbec893d9a7be5b5161c22de945f9bf":
        "4a1ad3ffebf0b9affefc77057bf8e47813d4e3eaaffc42e2083b6b38a2664902",
    "3f7b47ccf9726aab513eec397c197af23bb6b3b026e155967b1a7152f5d2c64b":
        "ab2ec121947a68734d0ac00117f599b2d0c472e0e399c9338584ff21ae426b6f",
}


def portal_target(name, pair):
    if name == "tunnels.kn5":
        return PORTAL_TARGETS.get(pair[1], pair[1])
    return pair[1]


def export(folder):
    """Erst vollständig prüfen, danach atomar je KN5 einsetzen. Nur im Export."""
    require(__debug__, 'Prüfungen deaktiviert')
    versions=json.loads(CATALOG.read_bytes())
    require(all(set(row)==set(PATCH) for row in versions.values()),'Katalog')
    for n in PATCH:
        require((folder/n).is_file() and not (folder/n).is_symlink(), n)
    current={n:digest(folder/n) for n in PATCH}
    valid=[row for row in versions.values() if all(current[n] in row[n] or current[n] == portal_target(n, row[n]) for n in PATCH)]
    require(len(valid)==1,'Unbekannte oder gemischte Basis. Neu abgleichen.')
    expected=valid[0]
    target={n:portal_target(n, expected[n]) for n in PATCH}
    changed=[n for n in PATCH if current[n]!=target[n]]
    if changed:
        with TemporaryDirectory(prefix='.anschluss38-',dir=folder) as temp:
            for n in changed:
                result=Path(temp)/n
                if target[n] != expected[n][1]:
                    from hd_portal38 import add_profiles
                    source=folder/n
                    if current[n] != expected[n][1]:
                        source=Path(temp)/'basis.kn5'
                        build(folder/n,source)
                        require(digest(source)==expected[n][1],n+' P38-Basis')
                    add_profiles(source,result)
                else:
                    build(folder/n,result)
                require(digest(result)==target[n],n+' Ergebnis')
            require(all(digest(folder/n)==current[n] for n in PATCH),'Paralleländerung')
            for n in changed:
                os.replace(Path(temp)/n,folder/n)
    print(f'P38 Anschlüsse: {len(changed)} gebaut, {len(PATCH)-len(changed)} vorhanden',flush=True)
