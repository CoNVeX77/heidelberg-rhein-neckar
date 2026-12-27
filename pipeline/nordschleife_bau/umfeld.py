"""Optischer Ausbau 4–6 für die versetzte Nordschleife im Komplett-Layout.
python -B pipeline/nordschleife_bau/umfeld.py
Benötigt den Grundbau und Pakete 1–3 als Platzierungsreferenz.
Fiktive Ausstattung auf Basis GeoBasis-DE / LVermGeoRP (2025), dl-de/by-2-0
und Gebäude der OpenStreetMap-Mitwirkenden. Keine physikalischen Netze.
"""
from pathlib import Path
import json
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree, ConvexHull
from ausbau import (Pack, Height, BASE, NS, BUILD, XZ, Y, unit, axes, read, triangles,
                    COLORS, WHITE, GREY, DARK, ZINC, RED, YELLOW, ORANGE, label, dds_bc1)
import parkautos as cars

OUT = BUILD / "nordschleife_umfeld"
rng = np.random.default_rng(180612)
BLUE, MINT, OCHRE, NAVY, SAND = "#2172a7", "#51bcac", "#c89552", "#213047", "#d9c7aa"
GREEN = ["#465835", "#526437", "#748449", "#586c42", "#8d945b", "#384f31"]
CLOTH = [NAVY, BLUE, RED, MINT, WHITE, YELLOW, DARK, ORANGE]
GLASS = "#354c5a"
SKIN = ["#b57554", "#db9869", "#f0bf97", "#8f5643"]
SWATCH = [BLUE,MINT,OCHRE,NAVY,SAND,GLASS,*GREEN,*SKIN,"#483836","#d5af6e","#744333"]
LIGHTS = []
placements = []
models = {}


class Detail(Pack):
    def __init__(self, suffix):
        super().__init__("nordschleife_"+suffix)
        for i,col in enumerate(SWATCH,len(COLORS)):
            x = 64*i
            ImageDraw.Draw(self.atlas).rectangle((x,0,x+63,63),fill=col)
            self.ids[col] = (x+12,12,x+52,52)
        self.group = "lack"

    def tile(self,key,im):
        if key in self.ids:
            return
        i = len(self.ids)-len(COLORS)-len(SWATCH)
        x,y = i%4*512,128+i//4*256
        assert y+256<=2048
        self.atlas.paste(im.resize((512,256),Image.Resampling.LANCZOS),(x,y))
        self.ids[key]=(x+3,y+3,x+509,y+253)

    def mesh(self, pts, indices, uv, mat=None, normals=None):
        mat=mat or self.group
        name=self.name+"_"+mat
        self.k.add_mesh(name, np.asarray(pts), indices, name, normals=normals, uv=uv,
                        cast_shadows=False,group=name,lod_out=390 if mat=="laterne" else 260)

    def face(self,points,tag,uv=None,ground=False):
        a,b,c,d=np.array(self.ids[tag])/2048
        self.mesh(points,[[0,1,2],[0,2,3]],[[a,d],[c,d],[c,b],[a,b]])

    def tri(self,pts,col):
        a,b,c,d=np.array(self.ids[col])/2048
        self.mesh(pts,[[0,1,2]],[[a,b],[a,d],[c,d]])

    def save(self):
        tex=self.name+".dds"
        self.k.add_texture(tex,dds_bc1(self.atlas))
        for mat in sorted({k[1] for k in self.k.groups}):
            refl=mat.endswith("_reflex")
            self.k.add_material(mat,"ksPerPixel",
                dict(ksAmbient=.47,ksDiffuse=.49,ksSpecular=1.1 if refl else .075,
                     ksSpecularEXP=36.,ksAlphaRef=0.,ksEmissive=(0.,0.,0.)),
                dict(txDiffuse="ns_camping_auto.dds" if mat.endswith("_auto") else tex))
        self.k.flush_groups(cell=160)
        f=OUT/(self.name+".kn5")
        self.k.write(f)
        textures,mats,ms,_=read(f)
        assert all(m["tex"]["txDiffuse"] in dict(textures) for m in mats)
        assert len({m["name"] for m in ms})==len(ms)
        for m in ms:
            assert not m["name"][0].isdigit() and not m["cast_shadows"] and m["lod_out"]<650
            assert np.isfinite(m["v"]).all() and m["i"].max()<len(m["v"])
            a,b,c=m["v"][m["i"],:3].astype(float).transpose(1,0,2)
            assert np.linalg.norm(np.cross(b-a,c-a),axis=1).min()>1e-8, m["name"]
        self.count.update(meshes=len(ms),dreiecke=sum(len(m["i"]) for m in ms),bytes=f.stat().st_size)
        print(self.name,dict(self.count),flush=True)
        return dict(self.count)


def bases():
    global ring,road,ter,trees,houses,rails,obstacles,T,R,objects,detail
    ring=np.load(NS/"bau_karte.npz")["V"].reshape(-1,21,3)
    road=cKDTree(ring[:,10,XZ])
    T,R=axes(ring[:,10])
    ter=Height(triangles(read(BASE/"nordschleife_gelaende.kn5")[2]))
    objects=read(BASE/"nordschleife_objekte.kn5")[2]
    detail=read(BUILD/"nordschleife_details/nordschleife_details.kn5")[2]
    guard=read(BUILD/"nordschleife_ausbau/nordschleife_sicherung.kn5")[2]
    trees=cKDTree(np.vstack([m["v"][:,:3].reshape(-1,4,3).mean(1)[:,XZ] for m in objects
                              if m["name"].startswith("ns_baeume")]))
    houses=cKDTree(np.vstack([m["v"][:,XZ] for m in objects if m["name"].startswith("ns_haus")]))
    rails={}
    for side in "LR":
        pos=np.vstack([m["v"][:,:3].reshape(-1,8,3)[:,4:].mean(1) for m in objects
                       if m["name"].startswith("ns_pfosten_"+side+"_")]).astype(float)
        idx=road.query(pos[:,XZ])[1]
        rails[side]=pos,idx
    obstacles=cKDTree(np.vstack([m["v"][:,XZ] for m in guard+detail if not m["transparent"]]
                               +[p[:,XZ] for p,i in rails.values()]))


def car(p,c,r,form,colour,heights):
    if form not in models:
        models[form]=cars._modell(form)
    v,n,tri,uv,lk=models[form]
    t=np.cross(Y,r)
    base=np.array([r,t,Y])
    sx,sy=np.linalg.lstsq(np.array([[a,b] for a in (-1.45,1.45) for b in (-.77,.77)]),
                          heights-heights.mean(),rcond=None)[0]
    points=c+v@base+(v[:,0]*sx+v[:,1]*sy)[:,None]*Y
    uv=uv.copy()
    uv[lk==1]=cars._streifen_uv(uv[lk==1],list(cars.FORMEN).index(form),colour)
    p.mesh(points,tri,uv,"auto",n@base)
    if form=="transporter":
        # Hochdach, Seitenfenster, Zierstreifen und Markisenkasten.
        col=BLUE if colour==4 else MINT
        for sign in (-1,1):
            for x in (-1.36,-.35):
                o=c+x*r+sign*1.065*t+Y*(1.46+sx*x+sign*sy)
                p.box(o,r,.78,.53,.06,DARK)
                p.panel(o+.037*sign*t,-sign*r,.70,.44,GLASS)
            p.box(c+sign*1.07*t-.45*r+Y*.98,r,3.54,.12,.07,col)
        p.box(c-.37*r+Y*2.15,r,3.95,.43,1.97,WHITE)
        p.box(c-.56*r+Y*2.40,r,.88,.13,.68,GREY)
        p.box(c-.37*r-1.03*t+2.10*Y,r,3.85,.13,.15,ZINC)
        p.count["wohnmobile"]+=1
    else:
        p.count["parkautos"]+=1


def canopy(p,c,r,col):
    t=np.cross(Y,r)
    for a in (-1,1):
        for b in (-1,1):
            p.box(c+1.47*(a*r+b*t)+.85*Y,r,.063,2.50,.063,ZINC)
    for side in [r,t,-r,-t]:
        v=np.cross(Y,side)
        low=c+2.14*Y-1.62*v
        p.box(low-.08*Y,side,3.24,.19,.065,col)
        f=[low-1.63*side,low+1.63*side,c+.45*side+2.98*Y-.45*v,c-.45*side+2.98*Y-.45*v]
        p.face(f,col)
        p.face(f[::-1],col)
        p.panel(low-.136*Y-.034*v,side,3.2,.035,WHITE)
    p.box(c+2.98*Y,r,.92,.035,.92,WHITE)
    for z in (-.74,.74,0):
        hh=.76 if z==0 else .44
        p.box(c+hh*Y+t*z,r,2.10,.07,.63 if z==0 else .28,OCHRE)
        for a in (-1,1):
            p.box(c+hh*.5*Y+t*z+.84*r*a,r,.06,hh+.44,.16,GREY)
    p.count["pavillons"]+=1


def flag(p,c,r,j):
    t=np.cross(Y,r)
    p.box(c+2.42*Y,r,.058,5.25,.058,ZINC)
    key="fahne"+str(j%4)
    if key not in p.ids:
        im=Image.new("RGB",(512,256),[RED,BLUE,NAVY,MINT][j%4])
        d=ImageDraw.Draw(im)
        for x in range(16):
            for y in range(2):
                if (x+y)%2==0:
                    d.rectangle((x*32,192+y*32,x*32+31,223+y*32),fill=WHITE)
        label(im,["HD  53","T13","RING","06221"][j%4],(47,32,418,126))
        p.tile(key,im)
    a,b,u,v=np.array(p.ids[key])/2048
    for i in range(6):
        def top(x):
            return c+Y*(4.97-x*.026)+x*r*.35+t*math.sin(j+x*1.5)*.12
        h=1.02*Y
        q=[top(i)-h,top(i+1)-h,top(i+1),top(i)]
        l=a+(u-a)*i/6
        e=a+(u-a)*(i+1)/6
        uv=[[l,v],[e,v],[e,b],[l,b]]
        for k in (1,-1):
            p.mesh(q[::k],[[0,1,2],[0,2,3]],uv[::k])
    p.count["fahnen"]+=1


def fan(p,c,r):
    t=np.cross(Y,r)
    scale=rng.uniform(.91,1.09)
    jacket=rng.choice(CLOTH)
    skin=rng.choice(SKIN)
    pants=rng.choice([DARK,GREY,NAVY,BLUE])
    def body(a,b,w,h,col):
        a,b=c+scale*np.array(a)@np.array([r,Y,t]),c+scale*np.array(b)@np.array([r,Y,t])
        axis=unit(b-a)
        right=unit(np.cross(axis,t if abs(axis@t)<.95 else r))
        v=np.cross(axis,right)
        ang=np.arange(6)*math.pi/3
        ring=np.cos(ang[:,None])*right+np.sin(ang[:,None])*v
        pts=np.vstack([a+w*scale*ring,b+h*scale*ring,a,b])
        idx=[]
        for i in range(6):
            j=(i+1)%6
            idx.extend([(i,j,j+6),(i,j+6,i+6),(12,j,i),(13,i+6,j+6)])
        x,y,z,k=np.array(p.ids[col])/2048
        p.mesh(pts,idx,np.tile([(x+z)/2,(y+k)/2],(14,1)))
    photo=rng.random()<.24
    for a in (-1,1):
        body([a*.135,-.06,0],[a*.09,.86,0],.078,.103,pants)
        body([a*.195,1.37,0],[a*.245,1.13,-.06],.084,.07,jacket)
        body([a*.245,1.13,-.06],[a*.09,1.48,-.24] if photo else [a*.22,.91,-.14],.067,.047,jacket)
    body([0,.81,0],[0,1.43,0],.178,.239,jacket)
    body([0,1.42,0],[0,1.67,-.025],.109,.127,skin)
    body([0,1.64,-.02],[0,1.75,0],.139,.091,rng.choice([DARK,"#483836",jacket]))
    if photo:
        p.box(c+(1.51*Y-.26*t)*scale,r,.25,.135,.15,DARK)
        body([0,1.5,-.32],[0,1.5,-.49],.059,.078,DARK)
        p.count["fotografen"]+=1
    else:
        p.count["fans"]+=1


def camping():
    p=Detail("camping")
    p.k.add_texture("ns_camping_auto.dds",cars.atlas())
    # Meter ab T13 und seitliche Entfernung. Blick der Zuschauer zur Fahrbahn.
    for start,end,side in [(14120,14425,-1),(14910,15085,1),(8010,8070,-1)]:
        def places(kind,seq,radius):
            for st,offset in seq:
                i=int(st*2)
                along=side*T[i]
                c=ring[i,10]+side*offset*R[i]
                if road.query(c[XZ])[0]<10+radius or trees.query(c[XZ])[0]<radius+1.35:
                    continue
                if houses.query(c[XZ])[0]<radius+4 or obstacles.query(c[XZ])[0]<radius+1.5:
                    continue
                if any(np.linalg.norm(c[XZ]-x[XZ])<radius+d for x,d,_ in placements):
                    continue
                b=np.cross(Y,along)
                wheels=np.array([c+a*along+z*b for a in (-1.45,1.45) for z in (-.77,.77)])
                coords=np.vstack([c,wheels,c+radius*along,c-radius*along,c+radius*b,c-radius*b])
                h=ter.sample(coords,96)
                if not np.isfinite(h).all() or abs(h[0]-ring[i,10,1])>9:
                    continue
                c[1]=h[0]
                if kind in ("camper","auto"):
                    if np.ptp(h)>.58 or abs(h[1]+h[4]-h[2]-h[3])>.14 or abs(h[0]-h[1:5].mean())>.10:
                        continue
                    c[1]=h[1:5].mean()
                    form="transporter" if kind=="camper" else rng.choice(["limo","klein","suv","kombi"])
                    car(p,c,along,form,4 if kind=="camper" else rng.choice([5,6,7,9,10,11]),h[1:5])
                elif kind=="pavillon":
                    if np.ptp(h)>.51:
                        continue
                    canopy(p,c,along,rng.choice([BLUE,WHITE,MINT,RED]))
                elif kind=="fahne":
                    flag(p,c,along,p.count["fahnen"])
                else:
                    if np.ptp(h[5:])>.35:
                        continue
                    fan(p,c,unit(-along+rng.uniform(-.48,.48)*b))
                placements.append((c,radius,kind))
        if start==14120:
            places("camper",[(s,rng.uniform(29,38)) for s in range(start+6,end,14)],3.5)
            places("pavillon",[(s,rng.uniform(20,26)) for s in range(start+12,end,22)],2.55)
            places("auto",[(s,rng.uniform(38,48)) for s in range(start+3,end,9)],3.0)
        places("fahne",[(s,rng.uniform(16,21)) for s in range(start+8,end,35)],1.35)
        for group in range(start+4,end-4,14):
            places("fan",[(group+rng.uniform(-4,4),rng.uniform(12.5,19.5))
                          for _ in range(int(rng.integers(5,12)))],.57)
    assert p.count["wohnmobile"]>=3 and p.count["fans"]>=30
    return p


def glass(p):
    for kind in ("holz","weiss","laden","halle","tor","tuer"):
        frame={"holz":"#815841","tuer":"#76402a","halle":"#4e585b","tor":"#495562"}.get(kind,"#dedbc8")
        im=Image.new("RGB",(512,256),"#302f30")
        d=ImageDraw.Draw(im)
        d.rectangle((8,5,503,249),fill=frame)
        if kind=="tor":
            for y in range(13,235,22):
                d.rectangle((15,y,496,y+19),fill="#91a1a5" if y!=79 else "#2b4951")
        else:
            edge=94 if kind=="laden" else 22
            stop=142 if kind=="tuer" else 237
            for y in range(14,stop):
                u=int((y-14)*60/stop)
                d.line((edge,y,511-edge,y),fill=(83-u,112-u,128-u))
            for x in range(1,4 if kind=="halle" else 2):
                k=x*(128 if kind=="halle" else 256)
                d.rectangle((k-6,11,k+6,244),fill=frame)
            d.rectangle((edge,76,511-edge,83),fill=frame)
            if kind=="laden":
                for x in [9,430]:
                    for y in range(7,245,8):
                        d.rectangle((x,y,x+72,y+6),fill="#456559")
            if kind=="tuer":
                d.rectangle((54,157,450,233),outline="#412116",width=8)
                d.rectangle((384,146,481,152),fill="#c9b276")
        p.tile(kind,im)


def facades(p):
    glass(p)
    for m in objects:
        if not m["name"].startswith("ns_haus_ns_putz"):
            continue
        for chunk in m["i"].reshape(-1,4,3):
            ids=np.unique(chunk)
            if len(ids)!=4:
                continue
            a,b,c,d=m["v"][ids,:3].astype(float)
            if np.linalg.norm((b-c)[XZ])>.001 or np.linalg.norm((a-d)[XZ])>.001:
                continue
            mid=(a+b)*.5
            dist,i=road.query(mid[XZ])
            w=np.linalg.norm((b-a)[XZ])
            h=min(d[1],c[1])-mid[1]
            if dist>105 or w<2.6 or h<2.4 or abs(b[1]-a[1])>.1:
                continue
            r=unit((b-a)*[1,0,1])
            if np.cross(r,Y)@(ring[i,10]-mid)<0:
                r=-r
            out=np.cross(r,Y)
            if (ring[i,10]-mid)@out<.8:
                continue
            hall=w>29
            p.box(mid+out*.05+(h-.14)*Y,r,w-.05,.14,.16,GREY)
            p.box(mid+out*.07+r*(w*.5-.24)+Y*h*.49,r,.098,h*.98,.1,ZINC)
            p.count["fassaden"]+=1
            base=ter.sample(np.array([mid+out*.3]))[0]
            offset=max(.12,base-mid[1]) if np.isfinite(base) else .3
            if offset>h-2.25:
                continue
            p.panel(mid+out*.041+Y*(offset+.13),r,w-.1,.26,GREY)
            levels=max(1,int((h-offset)/2.75))
            size=min(3.55,(h-offset)/levels)
            n=max(1,int(w/(4.8 if hall else 3.25)))
            style="halle" if hall else rng.choice(["holz","weiss","laden"])
            entrance=int(rng.integers(n))
            for k in range(min(5,levels)):
                for j in range(n):
                    center=mid+out*.072+r*((j+.5-n*.5)*(w-.55)/n)+Y*(offset+k*size)
                    if k==0 and (j==entrance or hall and j%3==0):
                        height=min(3.05 if hall else 2.08,size-.14)
                        p.panel(center+Y*height*.5,r,3.54 if hall else 1.08,height,"tor" if hall else "tuer")
                        p.count["tore" if hall else "tueren"]+=1
                        continue
                    width=3.72 if hall else 1.92 if style=="laden" else 1.44
                    center+=Y*min(size*.57,1.66)
                    if rng.random()<.23:
                        p.group="fenster"
                        p.count["abendfenster"]+=1
                    p.panel(center,r,width,1.24,style)
                    p.group="lack"
                    if dist<62:
                        p.box(center-Y*.65,r,width+.1,.085,.22,SAND if not hall else ZINC)
                    p.count["fenster"]+=1


def shrubs(p):
    # Kleine Gruppen am Waldrand, unterbrochen durch freie Sichtachsen am Zaun.
    p.group="gruen"
    fans=cKDTree([x[XZ] for x,_,_ in placements])
    for side in (-1,1):
        ids=np.arange(100,len(T)-100,33)
        ids=ids+rng.integers(-12,13,len(ids))
        points=ring[ids,10]+side*R[ids]*rng.uniform(11,23,(len(ids),1))
        keep=(road.query(points[:,XZ])[0]>10.5)&(houses.query(points[:,XZ])[0]>6)
        keep&=(trees.query(points[:,XZ])[0]<14)&(obstacles.query(points[:,XZ])[0]>4.5)
        keep&=fans.query(points[:,XZ])[0]>6
        points=points[keep]
        ids=ids[keep]
        heights=ter.sample(points)
        for c,i,ground in zip(points,ids,heights):
            if not np.isfinite(ground) or abs(ground-ring[i,10,1])>5.5:
                continue
            cluster=c+rng.uniform(-1.85,1.85,(3,1))*T[i]+rng.uniform(-.6,.6,(3,1))*R[i]
            levels=ter.sample(cluster)
            for x,z in zip(cluster,levels):
                if not np.isfinite(z) or abs(z-ground)>.84:
                    continue
                x[1]=z
                size=rng.uniform(.49,1.19)
                # Unregelmäßige Hülle mit versetzten Blattringen.
                ang=np.arange(5)*math.tau/5+rng.random()
                v=np.c_[np.sin(ang),rng.uniform(-.33,.16,5),np.cos(ang)]
                top=np.c_[np.sin(ang+.59)*.66,rng.uniform(.44,.8,5),np.cos(ang+.59)*.66]
                pts=np.vstack([v,top,[0,1.07,0],[0,-.65,0]])*size
                hull=ConvexHull(pts)
                idx=hull.simplices.copy()
                a,b,d=pts[idx].transpose(1,0,2)
                invert=(np.cross(b-a,d-a)*hull.equations[:,:3]).sum(1)<0
                idx[invert]=idx[invert,::-1]
                col=rng.choice(GREEN[:4])
                l,u,r,b=np.array(p.ids[col])/2048
                p.mesh(x+pts,idx,np.tile([(l+r)/2,(u+b)/2],(len(pts),1)))
                p.count["buesche"]+=1


def umgebung():
    p=Detail("umgebung")
    facades(p)
    shrubs(p)
    assert p.count["fenster"] and p.count["buesche"]
    return p


def nacht():
    p=Detail("nacht")
    # Kleine Aufsätze direkt am oberen Ende real vorhandener Pfosten.
    for side,(pos,idx) in rails.items():
        prev=-100
        for j in np.argsort(idx):
            i=idx[j]
            if i-prev<60:
                continue
            prev=i
            r=R[i]
            c=pos[j]+Y*.082
            p.box(c,r,.128,.202,.051,DARK)
            p.group="reflex"
            for sign in (-1,1):
                p.panel(c+.028*sign*T[i],-sign*r,.092,.146,WHITE if side=="R" else "#e7bb92")
            p.group="lack"
            p.count["reflektoren"]+=1

    # Straßenlicht nur an bebauten Stellen. Anschluss unmittelbar hinter der Planke.
    fans=cKDTree([x[XZ] for x,_,_ in placements])
    for zone,start,end,side in [("T13",34,204,"L"),("Breidscheid",7940,8110,"R"),
                                ("Bruennchen",14186,14330,"L"),("Doettinger",18360,18496,"R")]:
        pos,idx=rails[side]
        outer=R[idx]*(1 if side=="R" else -1)
        for st in range(start,end,34):
            for j in np.argsort(abs(idx-2*st)):
                i=idx[j]
                if abs(i-2*st)>28:
                    break
                x=pos[j]+outer[j]*1.87
                if trees.query(x[XZ])[0]<3.2 or houses.query(x[XZ])[0]<4:
                    continue
                if obstacles.query(x[XZ])[0]<1 or fans.query(x[XZ])[0]<4:
                    continue
                if any(np.linalg.norm(x[XZ]-np.array(k["pos"])[XZ])<21 for k in LIGHTS):
                    continue
                h=ter.sample(x[None,:])[0]
                if not np.isfinite(h) or abs(h-pos[j,1]+1)>.95:
                    continue
                x[1]=h
                r=R[i]
                head=x+6.85*Y-2.42*outer[j]
                p.box(x+3.36*Y,r,.128,7.08,.128,ZINC)
                p.box(x+.46*Y,r,.23,1.12,.23,GREY)
                p.box(x+6.86*Y-1.11*outer[j],r,2.32,.128,.12,GREY)
                p.box(head,r,.94,.18,.46,DARK)
                p.group="laterne"
                p.panel(head-.097*Y,r,.84,.368,WHITE,-T[i])
                p.group="lack"
                LIGHTS.append(dict(zone=zone,meter=float(i/2),pos=(head-Y*.15).round(3).tolist()))
                p.count["leuchten"]+=1
                break
    assert len({k["zone"] for k in LIGHTS})==4 and p.count["reflektoren"]>500
    return p


def main():
    OUT.mkdir(exist_ok=True)
    bases()
    packages=[camping(),umgebung(),nacht()]
    report={p.name:p.save() for p in packages}
    (OUT/"lichter.json").write_text(json.dumps(LIGHTS,indent=2),encoding="utf8")
    (OUT/"pakete.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
