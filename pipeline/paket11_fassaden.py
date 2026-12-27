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

from collections import defaultdict, Counter
from shapely.ops import substring
from paket11_felder import lines


STREETS=[('Bergheim',475,5472,'Bergheimer Straße'),
         ('Neuenheim',477,5472,'Ladenburger Straße'),
         ('Handschuhsheim',477,5474,'Handschuhsheimer Landstraße')]

# Gemeinsame Farbpalette als ein einziges, kleines Material.
COLORS=[(161,148,127),(89,73,61),(40,47,45),(202,187,154),(106,40,34),
        (31,74,65),(44,67,86),(154,102,49),(97,58,40),(55,78,34),
        (109,135,60),(178,49,47),(217,171,140),(109,104,97),(55,44,40),(116,37,48)]


# Freie Gestaltung, keine echten Geschäfte. Zweites Schild pro Laden als Sortimentszeile.
LABELS=[
    ('BÄCKEREI KORN', 'BROT   ·   FEINGEBÄCK'),
    ('ATELIER  WEST', 'STOFF   &   SCHNITT'),
    ('BLÜTENWERK', 'BLUMEN   ·   KRÄUTER'),
    ('BUCH & BLATT', 'BÜCHER   ·   PAPIER'),
    ('RADSTUBE', 'RÄDER   ·   SERVICE'),
    ('LICHTBLICK', 'FOTO   ·   GALERIE'),
    ('CAFÉ LUISE', 'KAFFEE   ·   KUCHEN'),
    ('MARKTHALLE', 'OBST   &   GEMÜSE')]


def atlas():
    from PIL import Image, ImageDraw, ImageFont
    from dds import dds_bc1
    img=Image.new('RGB',(1024,1024),COLORS[2])
    draw=ImageDraw.Draw(img)
    for i,c in enumerate(COLORS):
        x,y=i%8*128,640+i//8*192
        draw.rectangle((x,y,x+127,y+191),fill=c)
    for row,pair in enumerate(LABELS):
        for j,title in enumerate(pair):
            x,y=j*512,row*80
            color=COLORS[4+row//2]
            ink=(224,206,167)
            draw.rectangle((x,y,x+511,y+79),fill=color)
            draw.rectangle((x+14,y+10,x+497,y+69),outline=ink,width=1)
            fontfile=('georgiab.ttf','arialbd.ttf')[j or row%2]
            for size in range(38 if not j else 30,14,-1):
                font=ImageFont.truetype(str(Path('C:/Windows/Fonts')/fontfile),size)
                if font.getlength(title)<412:break
            draw.text((x+256,y+39),title,font=font,fill=ink,anchor='mm')
            for cx in [x+34,x+478]:
                draw.polygon([(cx-5,y+40),(cx,y+34),(cx+5,y+40),(cx,y+46)],fill=ink)
    return dds_bc1(img)


class Form:
    def __init__(self):
        self.v,self.uv,self.tri=[],[],[]

    def face(self,points,color,both=False):
        start=len(self.v)
        self.v.extend(points)
        self.uv.extend([((color%8+.5)/8,(736+color//8*192)/1024)]*len(points))
        # Getrennte Eckpunkte verhindern, dass sich Vorder- und Rückseitennormalen aufheben.
        if both:
            self.v.extend(points)
            self.uv.extend(self.uv[-len(points):])
        for i in range(1,len(points)-1):
            t=[start,start+i,start+i+1]
            self.tri.append(t)
            if both:self.tri.append([ix+len(points) for ix in reversed(t)])

    def ledge(self,x,y,z,width,height,depth,color):
        # Vorderseite, Stirnen, Unterseite und Oberseite. Rückseite an der Wand bleibt offen.
        l,r=x-width/2,x+width/2
        b,t=y,y+height
        f=z+depth
        self.face([(l,b,f),(r,b,f),(r,t,f),(l,t,f)],color)
        self.face([(l,t,f),(r,t,f),(r,t,z),(l,t,z)],color)
        self.face([(l,b,z),(r,b,z),(r,b,f),(l,b,f)],color)
        if depth<.19 and width>1.3:
            return  # Enden schmaler Fensterbänke sind unterhalb der Sichtschwelle.
        self.face([(r,b,f),(r,b,z),(r,t,z),(r,t,f)],color)
        self.face([(l,b,z),(l,b,f),(l,t,f),(l,t,z)],color)

    def mesh(self,k,origin,axis,normal,tag,cell):
        local=np.array(self.v)
        pts=origin+local[:,0,None]*axis+local[:,1,None]*[0,1,0]+local[:,2,None]*normal
        idx=np.array(self.tri)
        k.add_mesh(tag,pts,idx,'p11_fassaden',uv=np.array(self.uv),group=tag+'_'+str(cell),
                   cast_shadows=False,lod_out=106.)
        return pts


def shop(color,pattern,label,sub,shade,side,door):
    m=Form()
    # Das Schild verdeckt das helle Band. Glasfläche und Nachtmaske bleiben frei.
    m.ledge(0,3.085,.009,3.49,.50,.083,2)
    m.face([(-1.73,3.095,.098),(1.73,3.095,.098),(1.73,3.575,.098),(-1.73,3.575,.098)],color)
    x,y=512*sub,80*label
    m.uv[-4:]=[((x+u)/1024,(y+v)/1024) for u,v in [(8,74),(504,74),(504,6),(8,6)]]
    if not door:return m
    m.ledge(-.54*side,.18,.012,2.65,.105,.155,13)
    for x in [.80,1.79]:
        m.ledge(x*side,.29,.02,.055,2.56,.055,2)
    m.ledge(1.02*side,1.49,.035,.038,.44,.066,0)
    if not shade:return m
    m.ledge(0,3.015,.009,3.84,.12,.17,2)
    # Bespannung mit Volant und zwei Gelenkarmen. Oberhalb der Ladenfenster.
    for i in range(13):
        l=-1.87+i*3.74/13
        r=l+3.74/13
        c=color if i%2==0 or not pattern else 3
        m.face([(l,2.67,1.08),(r,2.67,1.08),(r,3.12,.10),(l,3.12,.10)],c,True)
        m.face([(l,2.67,1.08),(l,2.50,1.08),((l+r)*.5,2.455,1.08),
                (r,2.50,1.08),(r,2.67,1.08)],c,True)
    for x in [-1.57,1.57]:
        m.face([(x,2.57,.02),(x,2.61,.02),(x,2.675,1.06),(x,2.635,1.06)],2,True)
    return m


def window(style,flowers,seed):
    m=Form()
    m.ledge(0,.776,.01,1.43,.107,.185,style)
    if flowers:
        m.ledge(0,.888,.04,1.02,.148,.176,8)
        m.ledge(0,1.006,.042,1.06,.04,.192,1)
        rng=np.random.default_rng(seed)
        for i in range(6):
            x=-.433+i*.17
            y=rng.uniform(1.09,1.20)
            c=9+i%2
            m.face([(x-.14,1.025,.18),(x+.11,1.024,.19),(x+.05,y,.22),(x-.065,y+.045,.18)],c,True)
            m.face([(x-.066,y-.05,.225),(x+.064,y-.05,.231),(x+.013,y+.044,.205)],11+(seed%2),True)
    return m


def fronts(ms,mats,ln,cat):
    # Die tatsächlichen UV-Achsen der verbauten Fenster zurück in Weltkoordinaten abbilden.
    typ='fac_'+cat+'_'
    fs=np.concatenate([m['v'][m['i'],:8] for m in ms if mats[m['mat']]['name'].startswith(typ)]).astype(float)
    centers=fs[:,:,:3].mean(axis=1)
    xy=centers[:,[0,2]]*[1,-1]+ORIGIN
    mask=sh.distance(sh.points(xy),ln)<30
    groups=defaultdict(list)
    for tri in fs[mask]:
        uv=tri[:,6:8]
        if abs(np.linalg.det(uv[1:]-uv[0]))<.001:continue
        axis,down=np.linalg.solve(uv[1:]-uv[0],tri[1:,:3]-tri[0,:3])
        size=4 if cat=='shopgf' else 3
        dx,dy=np.linalg.norm(axis),-down[1]
        if cat=='shopgf' and (abs(dx-size)>.025 or abs(dy-size)>.025):continue
        if cat=='res' and not (2.51<dx<3.92 and 2.55<dy<3.66):continue
        axis=axis/np.linalg.norm(axis)
        n=tri[0,3:6]
        if abs(n[1])>.005 or abs(np.dot(axis,n))>.01:continue
        sign=1 if np.dot(np.cross(axis,[0,1,0]),n)>0 else -1
        # Ursprung bei der nächsten ganzen UV-Achse, um Rundungsfehler zu begrenzen.
        iu=round(uv[:,0].mean())
        origin=tri[0,:3]-axis*(uv[0,0]-iu)*dx+[0,uv[0,1]*dy,0]
        for j in range(int(np.floor(uv[:,0].min())),int(np.ceil(uv[:,0].max()))):
            base=origin+axis*(j+.5-iu)*dx
            key=tuple(np.round([*base,*n],2))
            groups[key].append((base,n,axis*sign,sh.Polygon(np.column_stack([(uv[:,0]-j-.5)*dx*sign,-uv[:,1]*dy])),sign,dx,dy))
    return groups.values()


def district(k,rs,site):
    tag,x,y,roadname=site
    box=sh.box(x*1000+12,y*1000+12,x*1000+1988,y*1000+1988)
    ln=max(lines(rs,roadname,box),key=lambda l:l.length)
    name=f'block_{x}_{y}.kn5'
    assert (W/'fenster/manifest.json').exists(), 'Zuerst paket11_fenster.py ausführen'
    _,mats,ms,_=kn5_read.read(W/'fenster'/name)
    roads=surface(ms,('1ROAD_block','1ROAD_trk'),ln.buffer(32))
    lookup=sh.STRtree(sh.polygons(roads[:,:,[0,2]]))
    walls=surface(ms,'walls',ln.buffer(27))
    facelines=sh.STRtree(sh.linestrings(walls[:,:,[0,2]]))
    asphalt=sh.union_all(lookup.geometries)
    count=Counter()
    anchors=[]
    awnings=[]
    last={}
    for cat in ['shopgf','res']:
        groups=fronts(ms,mats,ln,cat)
        if cat=='shopgf':
            groups=sorted(groups,key=lambda g:ln.project(sh.Point(g[0][0][[0,2]]*[1,-1]+ORIGIN)))
        for group in groups:
            base,n,axis,_,side,dx,dy=group[0]
            xy=base[[0,2]]*[1,-1]+ORIGIN
            v=n[[0,2]]*[1,-1]
            pt=sh.Point(xy)
            along=ln.project(pt)
            to=np.array(ln.interpolate(along).coords[0])-xy
            dist=np.linalg.norm(to)
            if dist>22 or dist<3.7 or to@v<.83*dist:continue
            ray=sh.LineString([xy+.14*v,xy+to*.91])
            if len(facelines.query(ray,predicate='intersects')):continue
            ix=lookup.nearest(pt)
            street=roads[ix,:,1].mean()
            clearance=pt.distance(lookup.geometries[ix])
            if clearance<.68 or clearance>17:continue
            plane=sh.union_all([g[3] for g in group]).buffer(.004)
            seed=int(abs(round(xy[0]*2)+round(xy[1]*3)))
            cell=int(along//75)
            if cat=='shopgf':
                if not -1.05<base[1]-street<1.6:continue
                if not plane.covers(sh.box(-1.75,3.08,1.75,3.59)):continue
                door=plane.covers(sh.box(-1.91,.17,1.91,3.15))
                shade=door and seed%5!=0 and clearance>=2.1 and -.32<base[1]-street<.95
                label=int(along//11+int(xy[1]/40))%8
                corner=xy+v*1.08
                right=axis[[0,2]]*[1,-1]*1.92
                if sh.LineString([corner-right,corner+right]).distance(asphalt)<.45:shade=False
                # Pro Straßenseite zuerst der Ladenname, daneben das Sortiment.
                tangent=np.array(ln.interpolate(along+1).coords[0])-np.array(ln.interpolate(max(along-1,0)).coords[0])
                bank=tangent[0]*v[1]>tangent[1]*v[0]
                prev=last.get(bank)
                sub=0
                if prev:
                    pos,old,which,normal=prev
                    if 3.2<along-pos<4.8 and normal@v>.98 and which==0:
                        label,sub=old,1
                    elif label==old:
                        label=(old+3)%8
                last[bank]=(along,label,sub,v)
                style=label//2
                m=shop(4+style,style!=2,label,sub,shade,side,door)
                m.mesh(k,base,axis,n,'P11_'+tag,cell)
                count['markisen']+=int(shade)
                count['schilder']+=1
                anchors.append([round(along,2),*xy.tolist(),float(base[1])])
                if shade:awnings.append(anchors[-1])
            else:
                for floor in range(4):
                    low=(floor+.77/3)*dy
                    if base[1]+low-street<.4 or base[1]+low-street>11:continue
                    if not plane.covers(sh.box(-.24*dx,low,.24*dx,(floor+.80)*dy)):continue
                    boxplant=(seed+floor*3)%7==1 and floor<3
                    m=window(0 if seed%3 else 13,boxplant,seed)
                    m.v=np.asarray(m.v)*[dx/3,dy/3,1]
                    m.mesh(k,base+[0,dy*floor,0],axis,n,'P11_'+tag,cell)
                    count['fenster']+=1
                    count['kaesten']+=int(boxplant)
    print(tag,count)
    assert anchors and count['fenster']>10
    anchors=awnings or anchors
    dist=np.array(anchors)[:,0]
    focus=max(dist,key=lambda d:sum(abs(dist-d)<55))
    start=max(2,min(focus-92,ln.length-202))
    route=substring(ln,start,start+200)
    return dict(tag=tag,name=name,road=roadname,route=list(route.coords),detail=dict(count),anchors=anchors)


def main():
    rs=pickle.loads((W/'roads.pkl').read_bytes())
    k=kn5.KN5('P11_Fassaden')
    k.add_texture('p11_farben.dds',atlas())
    k.add_material('p11_fassaden','ksPerPixel',{'ksAmbient':.48,'ksDiffuse':.42,'ksSpecular':.02,'ksSpecularEXP':8.},
                   {'txDiffuse':'p11_farben.dds'})
    data=[district(k,rs,s) for s in STREETS]
    file=W/'p11_fassaden.kn5'
    k.write(file)
    tex,mat,ms,_=kn5_read.read(file)
    assert len(tex)==len(mat)==1
    for m in ms:
        assert not m['name'][0].isdigit() and not m['cast_shadows']
        assert (np.linalg.norm(m['v'][:,3:6],axis=1)>.9).all()
        assert np.isfinite(m['v']).all() and m['i'].max()<len(m['v'])
    print('Meshes',len(ms),'Dreiecke',sum(len(m['i']) for m in ms),'Bytes',file.stat().st_size)
    (W/'stadt.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()

