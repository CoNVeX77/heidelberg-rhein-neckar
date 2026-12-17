"""Heidelberg: Hockenheimring GP mit Rennphysik, Zeitnahme und AC-KI-Linien."""
import json
import struct
import sys

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

from config import AC_ROOT, BUILD, DOP_DIR, ORIGIN_E, ORIGIN_N, TRACK_NAME
from geo import sample
from kn5 import KN5
from kn5_read import read
from make_track import SURFACES
import textures

OUT = BUILD / 'hockenheim'
LID = 'hockenheim_gp'
TRACK = AC_ROOT / 'content/tracks' / TRACK_NAME
GP = [117568833,117568830,1386056979,117568831,117570493,446193573,117570506,
      117570503,117570502,117570507,15444543,117570511,117570513,117570496,117570499,117568832]
BLOCKS = [(e,n) for e in (467,469) for n in (5462,5464)]


def ac(xy, z):
    return np.column_stack((xy[:,0]-ORIGIN_E, z-100, ORIGIN_N-xy[:,1]))


def unit(v):
    return v / np.linalg.norm(v,axis=1)[:,None]


class Terrain:
    """Baryzentrische Höhen der tatsächlich eingebundenen Fahr- und Geländeflächen."""
    def __init__(self,staged=False,bounds=(-7900,-6000,3850,5700),block_dir=None):
        # bounds (AC x0,x1,z0,z1) – alter Kurs (hockenheim_alt.py) braucht Waldschleife bis E 471000
        x0,x1,z0,z1 = bounds
        triangles = []
        for e,n in BLOCKS:
            name=f'block_{e}_{n}.kn5'
            path=OUT/'access_blocks'/name
            if block_dir is not None and (block_dir/name).exists():   # neu gebaute Blöcke vor dem Einspielen
                path,staged = block_dir/name,True
            _,_,meshes,_ = read(path if staged and path.exists() else TRACK/name)
            for m in meshes:
                if not m['name'].startswith(('1GRASS_', '1ROAD_block_', '1DIRT_','1ROAD_trk_')):
                    continue
                tri = m['v'][m['i'], :3].astype(float)
                tri = tri[(tri[:,:,0].max(1)>x0)&(tri[:,:,0].min(1)<x1)&
                          (tri[:,:,2].max(1)>z0)&(tri[:,:,2].min(1)<z1)]
                triangles.append(tri)
        t = np.concatenate(triangles)
        self.xy = np.stack((t[:,:,0]+ORIGIN_E,ORIGIN_N-t[:,:,2]),axis=2)
        self.z = t[:,:,1]+100
        self.tree = shapely.STRtree(shapely.polygons(self.xy))

    def heights(self,xy):
        i,j = self.tree.query(shapely.points(xy),predicate='intersects')
        a,b,c = self.xy[j].transpose(1,0,2)
        cross = lambda v,w: v[:,0]*w[:,1]-v[:,1]*w[:,0]
        det = cross(b-a,c-a)
        good = abs(det)>1e-8
        i,j,a,b,c,det = [v[good] for v in (i,j,a,b,c,det)]
        q = xy[i]-a
        u,v = cross(q,c-a)/det,cross(b-a,q)/det
        z = self.z[j]
        out = np.full(len(xy),-np.inf)
        np.maximum.at(out,i,z[:,0]+u*(z[:,1]-z[:,0])+v*(z[:,2]-z[:,0]))
        if not np.isfinite(out).all():
            raise ValueError(f'Gelände fehlt bei {xy[~np.isfinite(out)][0]}')
        return out


class Lane:
    def __init__(self,coords,closed,terrain,half=None):
        src = np.asarray(coords)
        s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(src,axis=0),axis=1))]
        self.length = s[-1]
        self.closed = closed
        curve = CubicSpline(s,src,axis=0,bc_type='periodic' if closed else 'natural')
        n = int(np.ceil(s[-1]/1.5))
        offset = LineString(src).project(Point(468450,5463985)) if closed else 0
        station = np.linspace(0,s[-1],n,endpoint=not closed)
        s_eval = (station+offset)%s[-1] if closed else station
        self.xy = curve(s_eval)
        self.f = unit(curve(s_eval,1))
        self.r = self.f[:,[1,0]] * [1,-1]
        self.half = (6.5+1.4*np.exp(-(np.minimum(station,s[-1]-station)/165)**2)
                     if closed else np.full(n,4.6))
        if half is not None:                     # eigene Breite je Station (alter Kurs: Wald schmaler)
            self.half = half(self.xy,station)
        mode = 'wrap' if closed else 'nearest'
        # Auf jeder Querlinie beide Ränder und das Fahrbahninnere berücksichtigen.
        ground = np.stack([terrain.heights(self.xy+self.r*(self.half*f)[:,None])
                           for f in np.linspace(-1,1,11)])
        high = ground.max(0)
        self.z = gaussian_filter1d(maximum_filter1d(high,13,mode=mode),3,mode=mode)+.035
        self.z = np.maximum(self.z,high+.025)
        self.step = station[1]
        self.k = (curve(s_eval,2)*self.r).sum(1)/np.linalg.norm(curve(s_eval,1),axis=1)**2

    def pos(self,d):
        return self.xy + self.r*np.asarray(d).reshape(-1,1)

    def index(self,s):
        return round(s/self.step)%len(self.xy)


def ribbon(k,name,a,b,za,zb,mat,closed=False,mask=None):
    pts = np.stack((ac(a,za),ac(b,zb)),axis=1).reshape(-1,3)
    i = np.arange(len(a) if closed else len(a)-1)
    if mask is not None:
        i=i[mask[i]]
    if not len(i):
        return
    j=(i+1)%len(a)
    tri=np.vstack((np.column_stack((2*i,2*i+1,2*j)),np.column_stack((2*i+1,2*j+1,2*j))))
    # Alle horizontalen Beläge von oben sichtbar machen.
    v=pts[tri]
    bad=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])[:,1]<0
    tri[bad]=tri[bad,::-1]
    k.add_mesh(name,pts,tri,mat,uv=pts[:,[0,2]]/4,group=name,lod_out=4500)


def material(k,name,color):
    tex='hhr_'+name+'.dds'
    k.add_texture(tex,textures.flat_dds(color))
    k.add_material('hhr_'+name,'ksPerPixel',{'ksAmbient':.48,'ksDiffuse':.52},{'txDiffuse':tex})
    return 'hhr_'+name


def dummy(k,name,lane,station,offset=0,lift=.18):
    i=lane.index(station)
    dx,dy=lane.f[i]
    m=np.eye(4)
    m[2,:3]=[dx,0,-dy]
    m[0,:3]=[-dy,0,-dx]
    m[3,:3]=ac(lane.xy[i:i+1]+lane.r[i]*offset,lane.z[i:i+1]+lift)[0]
    k.add_dummy(name,m)


def ai_file(path,lane):
    pts=ac(lane.xy,lane.z)
    nxt=np.roll(pts,-1,axis=0)
    if not lane.closed:
        nxt[-1]=pts[-1]+pts[-1]-pts[-2]
    delta=nxt-pts
    lengths=np.linalg.norm(delta,axis=1)
    speed=np.minimum(80,np.sqrt(9/np.maximum(abs(lane.k),.0001))) if lane.closed else np.full(len(pts),16.)
    # Früh genug vor den Kurven bremsen (m/s, m/s²).
    for i in range(len(pts)*2-1,-1,-1):
        j=i%len(pts)
        speed[j]=min(speed[j],np.sqrt(speed[(j+1)%len(pts)]**2+2*5*lengths[j]))
    with path.open('wb') as f:
        f.write(struct.pack('<4i',7,len(pts),0,0))
        distance=0
        for i,p in enumerate(pts):
            f.write(struct.pack('<4fi',*p,distance,i))
            distance+=lengths[i]
        f.write(struct.pack('<i',len(pts)))
        for i,d in enumerate(unit(delta)):
            f.write(struct.pack('<18f',speed[i],.7,0,0,min(10000,1/max(abs(lane.k[i]),1e-6)),
                                lane.half[i]-.35,lane.half[i]-.35,0,np.sign(lane.k[i]),0,1,0,
                                lengths[i],*d,0,d[1]))
        f.write(struct.pack('<i',0))


def brake_boards(k,gp,pit,apexes=((469795,5464506),(468720,5464630))):
    from dds import dds_bc1
    from PIL import ImageFont
    font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',88)
    pit_tree=cKDTree(pit.xy)
    for metres in (150,100,50):
        name=f'hhr_board_{metres}'
        img=Image.new('RGB',(256,128),(236,235,223))
        ImageDraw.Draw(img).text((128,64),str(metres),anchor='mm',font=font,fill=(24,27,30))
        k.add_texture(name+'.dds',dds_bc1(img))
        k.add_material(name,'ksPerPixel',{'ksAmbient':.55,'ksDiffuse':.5},{'txDiffuse':name+'.dds'})
        for ix,apex in enumerate(apexes):
            nearest=np.argmin(np.linalg.norm(gp.xy-apex,axis=1))
            i=gp.index(nearest*gp.step-metres)
            side=-1 if gp.k[nearest]>=0 else 1
            p=gp.xy[i]+gp.r[i]*(gp.half[i]+2.8)*side
            if pit_tree.query(p)[0]<7:continue
            ends=np.array([p-gp.r[i],p+gp.r[i]])
            z=sample(*ends.T)
            v=np.vstack((ac(ends,z+.16),ac(ends,z+1.16)))
            k.add_mesh(f'{name}_{ix}',v,[[0,1,2],[2,1,3],[2,1,0],[3,1,2]],name,
                       normals=np.tile([-gp.f[i,0],0,gp.f[i,1]],(4,1)),
                       uv=np.array([[0,1],[1,1],[0,0],[1,0]]),lod_out=500)


def build(staged=False,kx=None):
    # kx: hockenheim_komplett – filtert Dreiecke und schreibt nur den Kurs (GP mit Abzweigen)
    w=json.loads((OUT/'ways.json').read_text(encoding='utf-8'))
    ways=[w[str(i)] for i in GP]
    for a,b in zip(ways,ways[1:]+ways[:1]):
        assert a['nodes'][-1]==b['nodes'][0]
    coords=sum([v['xy'][:-1] for v in ways],[])+ways[-1]['xy'][-1:]
    terrain=Terrain(staged)
    gp=Lane(coords,True,terrain)
    pit=Lane(w['15446020']['xy'],False,terrain)
    tree=cKDTree(gp.xy)
    d,j=tree.query(pit.xy)
    blend=np.clip((gp.half[j]+pit.half+1-d)/2,0,1)
    pit.z=(1-blend)*pit.z+blend*(gp.z[j]+.012)
    access=LineString(json.loads((OUT/'access_trace.json').read_text())[0])
    tunnel=LineString(w['26336602']['xy'])
    # Das obere Streckendeck überbrückt den offenen Einschnitt im Geländemesh.
    crossing=np.argmin(shapely.distance(tunnel,shapely.points(gp.xy)))
    anchor=np.array([crossing-18,crossing+18])
    idx=np.arange(anchor[0],anchor[1]+1)
    gp.z[idx]=np.interp(idx,anchor,gp.z[anchor])
    junction=np.asarray(access.coords[-1])
    dist=np.linalg.norm(pit.xy-junction,axis=1)
    weight=np.clip((20-dist)/14,0,1)
    pit.z=(1-weight)*pit.z+weight*(terrain.heights(pit.xy)+.02)
    root=OUT/'package'
    layout=root/LID
    ui=root/'ui'/LID
    for folder in (layout/'ai',layout/'data',ui):
        folder.mkdir(parents=True,exist_ok=True)
    k=KN5('hockenheim_course')
    if kx is not None:
        kx.wrap(k,'gp')
    k.add_texture('hhr_asphalt.dds',textures.asphalt_dds())
    k.add_material('hhr_asphalt','ksPerPixel',{'ksAmbient':.48,'ksDiffuse':.52,'ksSpecular':.06},{'txDiffuse':'hhr_asphalt.dds'})
    white=material(k,'white',(226,225,218))
    blue=material(k,'blue',(44,92,157))
    steel=material(k,'steel',(135,143,146))
    concrete=material(k,'wall',(169,166,154))
    for ln,name in [(gp,'1ROAD_hhr'),(pit,'1ROAD_hhr_service')]:
        if ln is gp:
            # Rennasphalt mit Normal-Map + Gummispur, gleiche Geometrie/Höhen.
            import hockenheim_venue
            hockenheim_venue.race_surface(k,gp)
        else:
            ribbon(k,name,ln.pos(-ln.half),ln.pos(ln.half),ln.z,ln.z,'hhr_asphalt',ln.closed)
        for sign in (-1,1):
            mask=None if ln.closed else d>gp.half[j]+pit.half
            ribbon(k,'hhr_boundary',ln.pos(sign*(ln.half-.18)),ln.pos(sign*ln.half),
                   ln.z+.008,ln.z+.008,white,ln.closed,mask)
            # Schließt die Höhendifferenz zwischen Rennbelag und regionalem
            # Geländemesh auch an den überhöhten Außenrändern befahrbar.
            inner=ln.pos(sign*ln.half)
            outer=ln.pos(sign*(ln.half+3.8))
            other=gp if ln is pit else pit
            gap,near=cKDTree(other.xy).query(outer)
            join=gap>other.half[near]+2
            if ln is gp:
                join &= shapely.distance(tunnel,shapely.points(outer))>7
            else:
                join &= shapely.distance(access,shapely.points(outer))>4.8
            ribbon(k,'1DIRT_hhr_shoulder',inner,outer,ln.z-.012,terrain.heights(outer)+.012,
                   'hhr_asphalt',ln.closed,join)
    for sign in (-1,1):
        turn=gaussian_filter1d(gp.k,4,mode='wrap')*sign>.006
        for parity,mat in enumerate((white,blue)):
            mask=turn & ((np.arange(len(turn))//2)%2==parity)
            ribbon(k,'1ROAD_hhr_rumble_'+str(parity),gp.pos(sign*gp.half),gp.pos(sign*(gp.half+1.1)),
                   gp.z+.012,gp.z+.055,mat,True,mask)
    import hockenheim_venue                      # grün lackierte Flächen hinter den Curbs (Fotos)
    hockenheim_venue.painted_runoff(k,gp,terrain.heights)
    kies=hockenheim_venue.gravel(k,gp,terrain,w)   # Kiesbetten (Optik) aus Kurvengeometrie + Luftbild
    print(f'Kiesbetten {kies:.0f} m²')
    # Kartierte Leitplanken in Streckennähe als beidseitig wirksame Profile.
    gp_line=LineString(np.vstack([gp.xy,gp.xy[0]]))
    corridors=shapely.union_all([gp_line.buffer(9),LineString(pit.xy).buffer(5.3),access.buffer(4.8)])
    rails=0
    for rec in w.values():
        barrier=rec['tags'].get('barrier')
        if barrier not in ('guard_rail','wall'):
            continue
        geom=LineString(rec['xy'])
        if geom.distance(gp_line)>36 or geom.length<5:
            continue
        mat=concrete if barrier=='wall' else steel
        for line in shapely.get_parts(geom.intersection(gp_line.buffer(48)).difference(corridors)):
            if line.geom_type!='LineString' or line.length<4: continue
            xy=np.array(shapely.segmentize(line,4).coords)
            if np.min(np.linalg.norm(np.diff(xy,axis=0),axis=1))<.001:continue
            r=unit(np.gradient(xy,axis=0))[:,[1,0]]*[1,-1]
            z=sample(*xy.T)
            for side in (-1,1):
                edge=xy+side*.12*r
                # Vertikale Flächen: der zweite Durchgang kehrt die Windung um.
                bottom=z-.12 if barrier=='wall' else z+.12
                lo,hi=(bottom,z+.82) if side==1 else (z+.82,bottom)
                ribbon(k,'1WALL_hhr_'+barrier,edge,edge,lo,hi,mat)
            ribbon(k,'1WALL_hhr_'+barrier,xy-.12*r,xy+.12*r,z+.82,z+.82,mat)
            rails+=1
    # Auslaufzonen aus dem georeferenzierten DOP-Ausschnitt (Pixel -> UTM).
    # Belag und Altreifenspuren bleiben über die amtliche Luftbildtextur sichtbar.
    runoff=0
    for zone,poly in enumerate([
        [(921,91),(970,70),(978,73),(971,85),(920,113),(931,104)],
        [(695,195),(757,170),(766,185),(744,202),(698,209)],
        [(98,220),(118,180),(138,155),(129,172),(111,202),(101,231)],
        [(212,349),(224,335),(247,330),(264,340),(258,343),(242,339),(227,342),(218,358)]
    ]):
        shape=shapely.Polygon([(468175+x*1.75,5464680-y*1.75) for x,y in poly]).difference(corridors)
        for e in (468,469):
            for n in (5463,5464):
                piece=shape.intersection(shapely.box(e*1000,n*1000,(e+1)*1000,(n+1)*1000))
                if piece.area<1: continue
                name=f'hhr_dop_{e}_{n}'
                if name not in k._mat_index:
                    from dds import dds_bc1
                    with Image.open(DOP_DIR/f'{e}_{n}.jpg') as photo:
                        k.add_texture(name+'.dds',dds_bc1(photo.convert('RGB').resize((1024,1024))))
                    k.add_material(name,'ksPerPixel',{'ksAmbient':.45,'ksDiffuse':.45},{'txDiffuse':name+'.dds'})
                # Schnitt mit Geländedreiecken übernimmt deren exakte Neigung.
                pieces=shapely.intersection(shapely.polygons(terrain.xy[terrain.tree.query(piece)]),piece)
                tris=shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))
                v=np.array([np.asarray(t.exterior.coords)[:3] for t in tris if t.area>.008])
                if not len(v): continue
                a,b=v[:,1]-v[:,0],v[:,2]-v[:,0]
                rev=a[:,0]*b[:,1]-a[:,1]*b[:,0]<0
                v[rev]=v[rev,::-1]
                xy=v.reshape(-1,2)
                # An gemeinsamen Kanten kann ein Schnittpunkt numerisch neben
                # dem Ursprungsdreieck liegen. Nächstes Dreieck zur Auswertung.
                near=terrain.tree.nearest(shapely.points(xy))
                t=terrain.xy[near]; h=terrain.z[near]
                uvw=np.linalg.solve(np.swapaxes(t[:,1:]-t[:,:1],1,2),(xy-t[:,0])[:,:,None])[:,:,0]
                z=h[:,0]+np.sum(uvw*(h[:,1:]-h[:,:1]),axis=1)+.024
                k.add_mesh(f'1DIRT_hhr_runoff_{zone}_{e}_{n}',ac(xy,z),np.arange(len(xy)).reshape(-1,3),name,
                           uv=(xy-[e*1000,n*1000])/1000,lod_out=4000)
                runoff+=piece.area
    logic=KN5('hockenheim_race')
    def marking(station,offset,width,depth,mat,name):
        i=gp.index(station)
        center=gp.xy[i]+gp.r[i]*offset
        mid=np.array([center-depth/2*gp.f[i],center+depth/2*gp.f[i]])
        z=np.full(2,gp.z[i]+.014)
        ribbon(k,name,mid-width/2*gp.r[i],mid+width/2*gp.r[i],z,z,mat)
    marking(0,0,2*gp.half[0],.45,white,'hhr_finish')
    for i in range(20):
        s=-12-i*8
        off=(-1 if i%2 else 1)*3
        dummy(logic,f'AC_START_{i}',gp,s,off)
        marking(s+2.5,off,2.6,.15,white,'hhr_grid')
        for side in (-1,1):
            marking(s+1.8,off+1.24*side,.12,1.5,white,'hhr_grid')
        dummy(logic,f'AC_PIT_{i}',pit,265+i*9,2.3)
    for i,s in enumerate((0,gp.length*.33,gp.length*.68)):
        for side,off in [('L',-11),('R',11)]:
            dummy(logic,f'AC_TIME_{i}_{side}',gp,s,off,0)
    dummy(logic,'AC_HOTLAP_START_0',gp,-200)
    brake_boards(k,gp,pit)
    from hockenheim_furniture import paddock, guide_signs, underpass
    paddock(k,gp,pit,white,steel)
    guide_signs(k,access,white)
    portal_xy=np.asarray([tunnel.interpolate(s).coords[0] for s in np.linspace(0,tunnel.length,28)])
    underpass(k,tunnel,terrain.heights(portal_xy),concrete)
    if kx is not None:
        k.write(kx.out('gp'))
        return gp
    k.write(root/'hockenheim_course.kn5')
    logic.write(root/'hockenheim_logic.kn5')
    ai_file(layout/'ai/fast_lane.ai',gp)
    ai_file(layout/'ai/pit_lane.ai',pit)
    # Auf dem GP-Kurs gelten Gras und Schotter als außerhalb der Strecke.
    surf=SURFACES.strip().split('[SURFACE_')
    for i,s in enumerate(surf):
        if 'KEY=GRASS' in s or 'KEY=DIRT' in s or 'KEY=SAND' in s:   # Kies (SAND) ebenso
            surf[i]=s.replace('IS_VALID_TRACK=1','IS_VALID_TRACK=0')
    (layout/'data/surfaces.ini').write_text('[SURFACE_'.join(surf)+'\n')
    details=BLOCKS+[(465,5462)]
    names=['hockenheim_logic.kn5','hockenheim_course.kn5']+[f'block_{e}_{n}.kn5' for e,n in details]
    names += [f'far_{e}_{n}.kn5' for e in range(461,476,2) for n in range(5456,5472,2)
              if (e,n) not in details]
    if (TRACK/'trees.kn5').exists(): names.append('trees.kn5')
    (root/f'models_{LID}.ini').write_text(''.join(f'[MODEL_{i}]\nFILE={v}\nPOSITION=0,0,0\nROTATION=0,0,0\n\n' for i,v in enumerate(names)))
    low=gp.xy.min(0)-65; high=gp.xy.max(0)+65
    scale=(high[0]-low[0])/1024
    img=Image.new('RGBA',(1024,int(np.ceil((high[1]-low[1])/scale))))
    draw=ImageDraw.Draw(img)
    for ln,width in [(pit,2),(gp,5)]:
        xy=np.column_stack(((ln.xy[:,0]-low[0])/scale,(high[1]-ln.xy[:,1])/scale))
        draw.line([tuple(p) for p in xy]+([tuple(xy[0])] if ln.closed else []),fill='white',width=width)
    img.save(layout/'map.png')
    img.thumbnail((512,512)); img.save(ui/'outline.png')
    (layout/'data/map.ini').write_text(f'[PARAMETERS]\nWIDTH=1024\nHEIGHT={int(np.ceil((high[1]-low[1])/scale))}\nMARGIN=0\nSCALE_FACTOR={scale}\nX_OFFSET={ORIGIN_E-low[0]}\nZ_OFFSET={high[1]-ORIGIN_N}\nDRAWING_SIZE=10\nMAX_SIZE=1024\n')
    # Referenzluftbild, tatsächlich über den gesamten Kurs zusammengesetzt.
    canvas=Image.new('RGB',(2000,2000))
    for e in (468,469):
        for n in (5463,5464):
            with Image.open(DOP_DIR/f'{e}_{n}.jpg') as src:
                canvas.paste(src.resize((1000,1000)),((e-468)*1000,(5464-n)*1000))
    canvas.crop((175,320,1925,1370)).resize((1000,600)).save(ui/'preview.png')
    (ui/'ui_track.json').write_text(json.dumps(dict(name='Hockenheimring GP · Heidelberg Rhein-Neckar',
        description='Grand-Prix-Kurs mit eigener Boxengasse und drei Zeitmesslinien. Strecke und Leitplanken: © OpenStreetMap-Mitwirkende (ODbL). Gelände und Luftbild: LGL BW (dl-de/by-2-0).',
        length='4574 m',width='12–16 m',pitboxes='20',run='clockwise',country='Germany',city='Hockenheim',
        tags=['circuit','race','Germany'],author='heidelberg-rhein-neckar',version='1.0'),ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'GP {gp.length:.1f} m, Boxengasse {pit.length:.1f} m, {rails} Schutzwandstücke, {runoff:.0f} m² Auslaufzonen, max. Längsneigung {max(abs(np.roll(gp.z,1)-gp.z))/gp.step:.1%}')

if __name__=='__main__':
    build('--staged-access' in sys.argv)
