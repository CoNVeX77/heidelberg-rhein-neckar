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

import paket10_acker as ac
from shapely.ops import substring
from functools import lru_cache

# Lage von befahrbaren Korridoren, keine Aussage zum tatsächlich angebauten Getreide.
SITES=[('Grenzhof',469,5472,'K 9704'),('Ladenburg',471,5480,'L 536'),
       ('Sandhausen',475,5466,'L 598'),('Reilingen',469,5460,'Walldorfer Straße')]

def lines(rs,label,bb):
    seg=[r['line'].intersection(bb) for r in rs if not (r['bridge'] or r['tunnel'])
         and label in (r['name'],r['ref']) and r['line'].intersects(bb)]
    return [s for s in sh.get_parts(sh.line_merge(sh.union_all(seg))) if s.length>90]

def faces(ms,prefix,bounds):
    if not any(m['name'].startswith(prefix) for m in ms):
        return sh.Polygon()
    a=surface(ms,prefix,bounds)
    return sh.union_all(sh.polygons(a[:,:,[0,2]]))

def colliders(ms,bounds):
    walls=surface(ms,'walls',bounds)
    f=walls[:, :, [0,2]]
    return sh.union_all(sh.linestrings(f)).buffer(4)

def build(k,rs,site,layers,idx):
    tag,x,y,roadname=site
    e0,n0=x*1000,y*1000
    bb=sh.box(e0+28,n0+28,e0+1972,n0+1972)
    corridor=max(lines(rs,roadname,bb),key=lambda l:l.length)
    main=corridor.buffer(215)
    area=bb.intersection(main)
    name=f'block_{x}_{y}.kn5'
    _,_,ms,_=kn5_read.read(T/name)
    road=faces(ms,'1ROAD',area.buffer(30))
    track=faces(ms,'1DIRT',area.buffer(12))
    wall=colliders(ms,area)
    terrain=surface(ms,'1GRASS',area.buffer(20))
    safe=[track.buffer(4),wall]
    fields=[]
    for layer,(g,d,ids) in layers.items():
        subset=sh.STRtree(g).query(area.buffer(25),predicate='intersects')
        if not d:
            fields=[(g[j],ids[j]) for j in sorted(subset)]
        else:
            safe.append(sh.union_all(sh.intersection(g[subset],area.buffer(25))).buffer(d))
    avoid=sh.union_all(safe)
    clean=area.difference(sh.union_all([road.buffer(9),avoid.buffer(.85)]))
    choices=[]
    sample=corridor.buffer(52)
    for poly,source in fields:
        for part in sh.get_parts(poly.intersection(clean).buffer(-4).buffer(3.2)):
            if part.area < 4300 or part.distance(corridor)>45:continue
            part=part.simplify(.65)
            if part.distance(road)<8 or part.intersects(avoid):continue
            score=part.intersection(sample).area
            if score>1000:choices.append((score,part,source))
    chosen=[]
    for score,g,source in sorted(choices,key=lambda a:-a[0]):
        if any(g.distance(p)<.2 for p,_ in chosen):continue
        chosen.append((g,source))
        if len(chosen)==4:break
    print(tag,roadname,round(corridor.length),'m',len(choices),'Kandidaten',len(chosen),'ausgewählt')
    assert len(chosen)>=1
    shapes=[]
    details=[]
    for no,(g,source) in enumerate(chosen):
        kind=[0,2,1,0][no] if idx%2==0 else [2,0,1,2][no]
        cropname,_,height,width=ac.CROPS[kind]
        mat='p11_'+cropname.lower()
        v,f,xy=ac.cut(terrain,g,7.)
        coord=(xy-np.array(g.centroid.coords[0]))@ac.basis(g)
        u,w=coord.T
        uv=coord/[width,width*.76]+.5
        d=sh.distance(sh.points(xy),g.boundary)
        growth=.94+.055*np.sin(u*.87+w*.32)+.054*np.cos(w*.73-u*.26)
        v[:,1]+=.036+height*growth*np.minimum(1,d/1.35)
        k.add_mesh('P11_Feld_'+tag,v,f,mat,uv=uv,group=f'P11_{tag}_{cropname}',lod_out=710.,cast_shadows=False)
        foot=sh.union_all(sh.polygons(xy[f]))
        assert foot.area>g.area*.91 and foot.distance(road)>7.8 and not foot.intersects(avoid)
        shapes.append(foot)
        details.append(dict(id=source,area=round(foot.area),crop=cropname,distance=round(foot.distance(road),2)))
        if no < 2:
            edge(k,kind,foot.simplify(.1),terrain,corridor,tag)
    # Nur die straßenseitigen Feldraine auf vorhandenem Gras. Gehwege und Zufahrten aussparen.
    crops=sh.union_all(shapes)
    rim=crops.buffer(17).intersection(corridor.buffer(36)).intersection(bb)
    rim=rim.difference(sh.union_all([crops.buffer(-.08),road.buffer(.42),avoid]))
    rim=rim.buffer(-.35).buffer(.34).simplify(.09)
    v,f,xy=ac.cut(terrain,rim,4.)
    v[:,1]+=.019+np.minimum(1,sh.distance(sh.points(xy),rim.boundary))*(.052+.023*np.cos(xy[:,0]*1.3))
    assert sh.union_all(sh.polygons(xy[f])).distance(road)>.22
    pieces(k,'P11_Rain_'+tag,v,f,'p11_wiese',(xy-ORIGIN)/7.,315.,280.)
    # Bankett nur unmittelbar neben dem neuen Saum und vollständig auf Grasdreiecken.
    shoulder=road.buffer(.46).difference(road.buffer(.04)).intersection(rim.buffer(.65)).difference(avoid)
    shoulder=shoulder.buffer(-.086).buffer(.075).simplify(.015)
    if shoulder.area>8:
        v,f,xy=ac.cut(terrain,shoulder,3.8)
        d=sh.distance(sh.points(xy),road)
        v[:,1]+=.016+.009*np.sin(np.pi*d/.55)
        assert sh.union_all(sh.polygons(xy[f])).distance(road)>.01
        pieces(k,'P11_Bankett_'+tag,v,f,'p11_bankett',(xy-ORIGIN)/2.3,146.,155.)
    pts=sh.line_interpolate_point(corridor,np.arange(1,corridor.length,1))
    mean=np.array([p.centroid.coords[0] for p in shapes]).mean(axis=0)
    vals=sh.distance(pts,crops)
    pos=int(np.argmin(vals+np.linalg.norm(sh.get_coordinates(pts)-mean,axis=1)*.063))
    start=max(2,min(pos-92,corridor.length-205))
    segment=substring(corridor,start,min(corridor.length-1,start+200))
    return dict(tag=tag,name=name,road=roadname,fields=details,route=list(segment.coords))

def pieces(k,name,v,f,material,uv,limit,cell,normal=None):
    # Die 92-m-Nahstufe muss auch am Ende eines langen Schlages erscheinen.
    from kn5 import vertex_normals
    normal = vertex_normals(v,f) if normal is None else normal
    center=v[f].mean(axis=1)
    cells=np.floor(center[:,[0,2]]/cell).astype(int)
    key=cells[:,0]*100003+cells[:,1]
    for j,keyval in enumerate(np.unique(key)):
        selected=f[key==keyval]
        ix,remap=np.unique(selected,return_inverse=True)
        k.add_mesh(name+'_'+str(j),v[ix],remap.reshape(-1,3),material,uv=uv[ix],normals=normal[ix],
                   lod_out=limit,cast_shadows=False)


def edge(k, i, clip, terrain, roads, tag):
    radius=33
    mat = "p11_aehren_"+str(i)
    rng = np.random.default_rng(78+i)
    # Kurze, beidseitige Streifen laufen entlang der wirklichen Feldkontur.
    poly = sh.polygons(terrain[:, :, [0, 2]])
    lookup = sh.STRtree(poly)
    verts, uvs, faces = [], [], []
    def height(pt):
        idx = lookup.nearest(sh.Point(pt))
        if poly[idx].distance(sh.Point(pt)) > .03:
            return None
        a, b, c = terrain[idx]
        co = np.linalg.solve(np.stack([(b-a)[[0,2]], (c-a)[[0,2]]]).T, pt-a[[0,2]])
        return a[1]+co[0]*(b[1]-a[1])+co[1]*(c[1]-a[1])
    buffered = clip.buffer(.16)
    sh.prepare(buffered)
    for level in [.13, 1.17]:
        for g in sh.get_parts(clip.buffer(-level)):
            if g.area < 3:
                continue
            path = g.exterior
            for s in np.arange(0, path.length, 1.7):
                a, b = [np.array(path.interpolate(d).coords[0]) for d in (s, min(path.length,s+1.85))]
                if np.linalg.norm(b-a)<.33 or sh.Point(a).distance(roads)>radius:
                    continue
                a += rng.uniform(-.08,.08,2)
                b += rng.uniform(-.08,.08,2)
                if not buffered.covers(sh.LineString([a,b])):
                    continue
                ya, yb = height(a), height(b)
                if ya is None or yb is None or abs(ya-yb)>.4:
                    continue
                start = len(verts)
                off = rng.uniform(0, 1)
                for pt, h, u in [(a,ya,off),(b,yb,off+1)]:
                    x, n = pt-ORIGIN
                    tip = [.87, .28, .54][i]*rng.uniform(.79,1.12)
                    if i == 1:
                        tip *= .86+.26*np.sin(x*.88+n*.61)
                    verts.extend([(x,h-.025,-n),(x+.065,h+tip,-n+.016)])
                    uvs.extend([(u,.997),(u,.002)])
                for tri in [(0,1,2),(2,1,3)]:
                    faces.extend([[start+j for j in tri],[start+j for j in reversed(tri)]])
    if not faces:return
    k.add_texture(mat+'.dds', atlas(i))
    k.add_material(mat, 'ksPerPixelAT',
                   {'ksAmbient':.52, 'ksDiffuse':.38, 'ksSpecular':0., 'ksAlphaRef':.45},
                   {'txDiffuse':mat+'.dds'}, alpha_tested=True)
    pieces(k,'P11_Rand_'+tag+str(i),np.array(verts),np.array(faces),mat,np.array(uvs),
           92.,102.,np.tile([0.,1.,0.],(len(verts),1)))



atlas=lru_cache(None)(ac.blades)
def main():
    rs=pickle.loads((W/'roads.pkl').read_bytes())
    layers={p.stem:pickle.loads(p.read_bytes()) for p in sorted(W.glob('*_?.pkl'))}
    assert len(layers)==8
    k=kn5.KN5('P11_Landschaft')
    for i,(name,*_) in enumerate(ac.CROPS):
        ac.add_material(k,'p11_'+name.lower(),ac.grain_material(i))
    ac.add_material(k,'p11_wiese',dict(kn5_read.read(T/'nordschleife_gelaende.kn5')[0])['ns_grass.dds'])
    k.add_texture('p11_bankett.dds',Path('data/import_assets/de2/gravel.dds').read_bytes())
    k.add_material('p11_bankett','ksPerPixel',{'ksAmbient':.245,'ksDiffuse':.28,'ksSpecular':0.,'ksSpecularEXP':1.},
                   {'txDiffuse':'p11_bankett.dds'})
    report=[build(k,rs,site,layers,i) for i,site in enumerate(SITES)]
    file=W/'p11_felder.kn5'
    k.write(file)
    tex,mat,ms,_=kn5_read.read(file)
    for m in ms:
        assert not m['name'][0].isdigit() and not m['cast_shadows']
        assert np.isfinite(m['v']).all() and m['i'].max()<len(m['v'])
    print('Felder',sum(len(r['fields']) for r in report),'ha',sum(d['area'] for r in report for d in r['fields'])/10000)
    print('Materialien',len(mat),'Meshes',len(ms),'Dreiecke',sum(len(m['i']) for m in ms),'Bytes',file.stat().st_size)
    from winter import _adj
    # Verwendet die vorhandene Datumssteuerung der Strecke, ohne zusätzliche Skripte pro Bild.
    addon=_adj(['p11_wiese','p11_aehren_2','p11_junggetreide'],[('seasonWinter',.23,0)],'Paket 11 Feldrain')
    addon+=_adj(['p11_weizen','p11_stoppeln','p11_aehren_0'],[('seasonWinter',.20,0)],'Paket 11 Acker')
    (W/'p11_winter.ini').write_text(addon,encoding='utf8')
    (W/'regionen.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()

