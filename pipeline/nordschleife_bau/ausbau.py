"""Heidelberg, Nordschleife: Paket 2 (Anfahrt) und 3 (Streckensicherung).
Aufruf: python -B pipeline/nordschleife_bau/ausbau.py
Nur Grafik. Liest die gebauten KN5, schreibt ausschließlich build/nordschleife_ausbau.
Grundlage GeoBasis-DE / LVermGeoRP (2025), dl-de/by-2-0, © OpenStreetMap-Mitwirkende.
"""
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE))
from kn5 import KN5
from kn5_read import read
from textures import dds_rgba
from dds import dds_bc1

BUILD = PIPE.parent / "build"
NS = BUILD / "nordschleife"
BASE = NS / "karte"
OUT = BUILD / "nordschleife_ausbau"
Y = np.array([0., 1., 0.])
XZ = [0, 2]
WHITE, GREY, DARK, ZINC = "#eeeeda", "#596466", "#17262b", "#9aa7ad"
RED, ORANGE, YELLOW, GREEN = "#bc2532", "#fc591a", "#ffd14a", "#008253"
COLORS = [WHITE, GREY, DARK, ZINC, RED, ORANGE, YELLOW, GREEN, "#778278", "#e7bb92", "#237085"]


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def axes(path):
    t = np.gradient(path, axis=0)
    t[:, 1] = 0
    return unit(t), unit(np.cross(t, Y))


def label(tile, word, rect, color=WHITE):
    font = ImageFont.truetype("C:/Windows/Fonts/ARIALNB.TTF", 132)
    x,y,w,h = rect
    a,b,c,d = font.getbbox(word)
    mask = Image.new("L", (c-a+6,d-b+6))
    ImageDraw.Draw(mask).text((3-a,3-b),word,font=font,fill=255)
    tile.paste(color,(x,y,x+w,y+h),mask.resize((w,h),Image.Resampling.LANCZOS))


class Pack:
    def __init__(self, name):
        self.name = name
        self.k = KN5(name)
        self.atlas = Image.new("RGB",(2048,2048),DARK)
        self.ids = {}
        self.count = Counter()
        self.bounds = []
        self.paint = []
        for i,col in enumerate(COLORS):
            x = 64*i
            ImageDraw.Draw(self.atlas).rectangle((x,0,x+63,63),fill=col)
            self.ids[col] = (x+12,12,x+52,52)

    def tile(self, key, im):
        if key in self.ids:
            return
        i = len(self.ids)-len(COLORS)
        x,y = (i%4)*512, 128+(i//4)*128
        assert y+128 <= 2048
        self.atlas.paste(im.resize((512,128),Image.Resampling.LANCZOS),(x,y))
        self.ids[key] = (x+3,y+3,x+509,y+125)

    def sign(self, title, sub="", accent=YELLOW, bg=DARK, icon=""):
        key = (title,sub,accent,bg,icon)
        if key in self.ids:
            return key
        im = Image.new("RGB",(1024,128),bg)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((7,6,1016,121),radius=12,outline=WHITE,width=4)
        d.rectangle((19,15,34,112),fill=accent)
        left = 60
        if icon:
            left = 207
            if icon=="!":
                d.polygon([(49,108),(117,17),(185,108)],fill=accent)
                label(im,"!",(104,50,24,51),DARK)
            else:
                points=[(49,62),(112,24),(112,48),(179,48),(179,76),(112,76),(112,101)]
                if icon==">":
                    points=[(228-u,v) for u,v in points]
                d.polygon(points,fill=accent)
        w = min(978-left, max(340,len(title)*69))
        label(im,title,(left+(978-left-w)//2,17 if sub else 24,w,55 if sub else 80))
        if sub:
            w = min(975-left,len(sub)*38)
            label(im,sub,(left+(978-left-w)//2,80,w,31),accent)
        self.tile(key,im)
        return key

    def face(self, points, tag, uv=None, ground=False):
        pts = np.array(points,float)
        if uv is None:
            a,b,c,d = np.array(self.ids[tag])/2048.
            uv = [[a,d],[c,d],[c,b],[a,b]]
            mat = "lack"
            if isinstance(tag,tuple) and (tag[3]==GREEN or tag[0]=="SOS" or "TUNNELENDE" in tag[1]):
                mat = "hinweis"
        else:
            mat = tag
        if ground:
            self.paint.append(pts)
        elif mat!="draht":
            self.bounds.append(pts)
        group = self.name+"_"+mat
        self.k.add_mesh(group,pts,[[0,1,2],[0,2,3]],group,uv=uv,group=group,
                        cast_shadows=False,lod_out=230 if mat=="draht" else 370)

    def panel(self, c, r, w, h, tag, v=Y):
        a,b = r*w/2,v*h/2
        self.face([c-a-b,c+a-b,c+a+b,c-a+b],tag)

    def box(self, c, r, w, h, depth, tag):
        t = np.cross(Y,r)
        for a,b,x,y in [(r,t,w,depth),(t,-r,depth,w)]:
            for j in [-1,1]:
                self.panel(c-j*b*y/2,j*a,x,h,tag)
        for j in [-1,1]:
            self.panel(c+j*Y*h/2,r,w,depth,tag,t*j)

    def save(self):
        def mat(key,data,glow=0,cut=False):
            name = self.name+"_"+key
            texture=self.name+"_lack.dds" if data is None else name+".dds"
            if data is not None:
                self.k.add_texture(texture,data)
            self.k.add_material(name,"ksPerPixelAT" if cut else "ksPerPixel",
                dict(ksAmbient=.47,ksDiffuse=.47,ksSpecular=.05,ksSpecularEXP=12.,
                     ksAlphaRef=.48 if cut else 0.,ksEmissive=(glow,glow,glow)),
                dict(txDiffuse=texture),alpha_tested=cut)
        mat("lack",dds_bc1(self.atlas))
        if self.name.endswith("zufahrt"):
            mat("hinweis",None,.52)
            mat("licht",dds_bc1(Image.new("RGB",(16,16),WHITE)),.62)
            mat("bernstein",dds_bc1(Image.new("RGB",(16,16),"#ff9b0a")),2.6)
        else:
            img = Image.new("RGBA",(256,256),(66,73,71,0))
            pen = ImageDraw.Draw(img)
            for x in range(-256,513,32):
                for sign in (-1,1):
                    pen.line([(x,0),(x+sign*256,256)],fill=(73,79,80,255),width=2)
            mat("draht",dds_rgba(img),cut=True)
        self.k.flush_groups(cell=160)
        fn = OUT/(self.name+".kn5")
        self.k.write(fn)
        textures,materials,ms,_ = read(fn)
        assert len({m["name"] for m in ms})==len(ms)
        for m in ms:
            assert not m["name"][0].isdigit() and not m["cast_shadows"] and m["lod_out"]<650
            assert np.isfinite(m["v"]).all() and m["i"].max()<len(m["v"])
            a,b,c = m["v"][m["i"],:3].astype(float).transpose(1,0,2)
            assert np.linalg.norm(np.cross(b-a,c-a),axis=1).min()>1e-7,m["name"]
        self.count.update(meshes=len(ms),dreiecke=sum(len(m["i"]) for m in ms),bytes=fn.stat().st_size)
        print(self.name,dict(self.count))
        return dict(self.count)


def triangles(meshes):
    return np.concatenate([m["v"][m["i"],:3] for m in meshes]).astype(float)


class Height:
    """Höhe auf den tatsächlichen Dreiecken, ohne Extrapolation."""
    def __init__(self, tri):
        self.tri = tri
        self.tree = cKDTree(tri.mean(1)[:,XZ])

    def sample(self, pts, k=32):
        p = np.atleast_2d(pts)
        ids = self.tree.query(p[:,XZ],k=k)[1]
        a,b,c = self.tri[ids].transpose(2,0,1,3)
        v,w,d = b-a,c-a,p[:,None]-a
        def det(x,y):
            return x[...,0]*y[...,2]-x[...,2]*y[...,0]
        with np.errstate(divide="ignore",invalid="ignore"):
            u = det(d,w)/det(v,w)
            z = det(v,d)/det(v,w)
        valid = (u>=-.00001)&(z>=-.00001)&(u+z<=1.00001)
        idx = np.arange(len(p)),valid.argmax(1)
        return np.where(valid.any(1),a[idx][:,1]+v[idx][:,1]*u[idx]+w[idx][:,1]*z[idx],np.nan)


def lamp(pack, c, r, w, h, amber=False):
    a,b = w*r/2,h*Y/2
    pack.face([c-a-b,c+a-b,c+a+b,c-a+b],"bernstein" if amber else "licht",
              [[0,1],[1,1],[1,0],[0,0]])


def wall_sign(pack,c,r,w,h,key,warning=False):
    t=np.cross(Y,r)
    pack.box(c+t*.055,r,w+.055,h+.05,.10,DARK)
    pack.panel(c-.01*t,r,w,h,key)
    if warning:
        for j in (-1,1):
            q=c+r*j*(w/2-.16)+Y*(h/2+.18)
            pack.box(q,r,.30,.34,.15,DARK)
            lamp(pack,q-.085*t,r,.22,.21,True)
            pack.count["warnleuchten"]+=1

def zufahrt(roads,ring,terrain):
    p=Pack("nordschleife_zufahrt")
    m={x["name"]:x for x in roads}
    tube=[x for x in roads if x["name"].startswith("1ROAD_ns_tunnel_")]
    tube.sort(key=lambda x:int(x["name"].rsplit("_",1)[1]))
    grid=np.vstack([x["v"][:,:3].reshape(-1,9,3)[:-1] for x in tube]+[tube[-1]["v"][-9:,:3][None]]).astype(float)
    start=m["1ROAD_ns_rampe_sued"]["v"][:,:3].reshape(-1,9,3).astype(float)
    assert np.linalg.norm(start[-1]-grid[0],axis=1).max()<.01
    branch=m["1ROAD_ns_einfaedeln"]
    floor=Height(triangles([branch]))
    raw=np.load(BASE/"karten_linie.npz")["zufahrt"]
    q=np.c_[raw[:,0]-476000,raw[:,2]-100,5469000-raw[:,1]]
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q[:,XZ],axis=0),axis=1))]
    total=dist[-1]
    north=grid[-1,4]
    join=int(np.argmin(np.linalg.norm(q-north,axis=1)))
    station=dist[join]+np.dot(north-q[join],axes(q)[0][join])
    ds=np.arange(station+1,total-17,1)
    from scipy.interpolate import CubicSpline
    ext=CubicSpline(dist,q)(ds)
    extgrid=ext[:,None]+axes(ext)[1][:,None]*np.linspace(4.1,-4.1,9)[None,:,None]
    path=np.vstack([start[:-1],grid,extgrid])
    end=len(start)-1+len(grid)-1
    t,r=axes(path[:,4])
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path[:,4,XZ],axis=0),axis=1))]
    target=s[end]+total-station
    south=len(start)-1
    def at(metres):
        return int(np.argmin(abs(s-metres)))
    def point(i,x):
        return path[i,4]+x*r[i]
    def marking(vertices):
        v=np.asarray(vertices,float)
        if np.isnan(v).any():
            raise ValueError("Markierung außerhalb der Fahrbahn")
        p.face(v+.012*Y,WHITE,ground=True)
    # Tatsächliche Querprofile bis zum Tunnelende, danach Dreiecksinterpolation.
    check=Height(triangles([m["1ROAD_ns_rampe_sued"],*tube,branch]))
    for j in (0,1,-1):
        offset = np.clip(np.linalg.norm(path[:,0]-path[:,4],axis=1)-.26,0,3.8)*j
        strip=path[:,4,None]+(offset[:,None]+[-.066,.066])[:,:,None]*r[:,None]
        strip[:,:,1]=check.sample(strip.reshape(-1,3)).reshape(-1,2)
        for i in range(7,len(path)-1):
            rem=target-s[i]
            if j==0 and (rem<65 or 163<rem<197 or int(s[i]/3)%3!=0):
                continue
            if rem<(70 if j==1 else 46):
                continue
            marking([strip[i,0],strip[i,1],strip[i+1,1],strip[i+1,0]])
            p.count["linienfelder"]+=1

    def arrow(i,side,sign):
        for a,b,w1,w2 in [(-2,-.825,.15,.15),(-.825,.35,.15,.15),(.35,1.175,.81,.414),(1.175,2,.414,.018)]:
            v=np.array([point(i,side*2)+r[i]*dx+t[i]*dy*sign
                        for dx,dy in [(-w1,a),(w1,a),(w2,b),(-w2,b)]])
            v[:,1]=floor.sample(v)
            marking(v[::sign])
        p.count["pfeile"]+=1
    for remaining in (352,240,129,84,53):
        i=at(target-remaining)
        arrow(i,1,1)
        if remaining>=129:
            arrow(i,-1,-1)

    for i,sign,title,sub in [(south,1,"WILLKOMMEN AUF DER NORDSCHLEIFE","T13   /   ZUFAHRT   •   GEGENVERKEHR"),
                              (end,-1,"HEIDELBERG","L 535   /   SIEDELSBRUNN   •   GEGENVERKEHR")]:
        wall_sign(p,point(i,0)+7.03*Y-sign*t[i]*.23,r[i]*sign,11.5,1.42,p.sign(title,sub,"#92dfbd"))
        for side in (-1,1):
            c=point(i,side*5.25)+2.4*Y-sign*t[i]*.18
            lamp(p,c,r[i]*sign,.16,4.52)
        p.count["portale"]+=1

    for side in (1,-1):
        for i in range(south+5,end-3,6):
            lamp(p,point(i,4.86*side)+.55*Y,side*r[i],.105,.18)
            p.count["reflektoren"]+=1
        for i in range(south+24,end-10,46):
            near_south=s[i]-s[south] < s[end]-s[i]
            metres=round(min(s[i]-s[south],s[end]-s[i])/10)*10
            right= -side*t[i]
            key=p.sign(str(metres)+" m","AUSGANG",WHITE,GREEN,">" if near_south==(side==1) else "<")
            wall_sign(p,point(i,side*4.82)+1.85*Y,right,1.36,.63,key)
            p.count["fluchtweg"]+=1
        for i in range(south+43,end-15,96):
            c=point(i,side*4.78)+1.18*Y
            right=-side*t[i]
            p.box(c,right,.69,1.57,.28,RED)
            p.panel(c-side*r[i]*.15,right,.54,1.31,WHITE)
            p.panel(c-side*r[i]*.16-.17*Y,right,.36,.73,RED)
            p.panel(c-side*r[i]*.17+.43*Y,right,.51,.28,p.sign("SOS","",WHITE,RED))
            p.count["sos"]+=1
        for remain in (2000,1500,1000,500,200):
            i=at((s[end]-remain) if side==1 else (s[south]+remain))
            wall_sign(p,point(i,side*4.77)+3.13*Y,-side*t[i],2.65,.85,
                      p.sign("T13" if side==1 else "L 535",str(remain)+" m  /  TUNNELENDE"))
            p.count["distanz"]+=1

    def stand(c,right,key,w,h,warning):
        ground=terrain.sample(c,k=96)[0]
        assert np.isfinite(ground) and abs(c[1]-ground)<3,(c,ground)
        h0=max(ground,c[1])+1.55
        top=np.array([c[0],h0+h/2,c[2]])
        for dx in (-.32,.32):
            base=top+dx*w*right+np.cross(Y,right)*.15
            length=top[1]-ground+1.6
            p.box(base-length*.5*Y,right,.08,length,.08,ZINC)
        wall_sign(p,top,right,w,h,key,warning)
        p.count["wegweiser"]+=1

    for rem,title,sub,warning in [(330,"WENDEVERKEHR","IN 150 m",True),(216,"ACHTUNG","FAHRZEUGE WENDEN",True),
                                    (108,"NORDSCHLEIFE","VORFAHRT GEWÄHREN",True)]:
        i=at(target-rem)
        stand(point(i,6.12),r[i],p.sign(title,sub,YELLOW,DARK,"!"),3.12,.99,warning)
    # Rückweg auf der eigenen Spur. Richtungsanzeige auf der Runde links vor dem Abzweig.
    i=at(target-114)
    stand(point(i,-6.15),-r[i],p.sign("HEIDELBERG","L 535",WHITE,"#186343"),3.1,.94,False)
    i=2*68
    right=unit((ring[i,0]-ring[i,-1])*[1,0,1])
    stand(ring[i,-1]-4.4*right,right,p.sign("HEIDELBERG","ABZWEIG T13",YELLOW,DARK,"<"),3.16,1,False)
    # Kein festes Objekt auf einer der beiden Fahrspuren.
    horizontal=np.vstack(p.bounds)
    nearest=cKDTree(path[:,4,XZ]).query(horizontal[:,XZ])[0]
    assert np.min(nearest)>4.12,np.min(nearest)
    pts=np.vstack(p.paint)
    delta=pts[:,1]-check.sample(pts)
    assert np.isfinite(delta).all() and delta.min()>.003 and delta.max()<.025,(np.nanmin(delta),np.nanmax(delta),np.isnan(delta).sum())
    print("Bodenabstand mm",delta.min()*1000,delta.max()*1000)
    return p

# Streckenmeter ab T13, gestalterische Positionen. Links und rechts in Fahrtrichtung.
ZONEN = [
    (380,610,"R"),(755,965,"L"),(1230,1440,"R"),(2150,2400,"L"),
    (2910,3160,"R"),(3670,4000,"L"),(4780,5110,"R"),(5310,5570,"L"),
    (6120,6390,"R"),(6970,7180,"L"),(7320,7530,"R"),(7780,8040,"L"),
    (8440,8690,"R"),(8820,9140,"L"),(10840,11060,"R"),(11690,11990,"L"),
    (12015,12265,"R"),(13140,13430,"L"),(13530,13820,"R"),(14070,14590,"L"),
    (14210,14380,"R"),(14820,15200,"R"),(15540,15760,"L"),(16280,16520,"R"),
    (16840,17100,"L"),(17320,17570,"R"),(18140,18460,"L"),(19540,19780,"R"),
    (19900,20210,"L"),(20330,20690,"R")
]


def post(pack,c,r,number):
    """Überdachter Streckenposten mit Rückwand, Beobachter und gelber Flagge."""
    t=np.cross(Y,r)
    def box(x,y,z,w,h,d,col):
        pack.box(c+x*r+y*Y+z*t,r,w,h,d,col)
    box(0,-.26,0,2.52,.62,1.66,GREY)
    box(0, .05,0,2.65,.10,1.8,ZINC)
    for x in (-1.18,1.18):
        for z in (-.72,.72):
            box(x,1.2,z,.085,2.4,.085,GREY)
    box(0,1.18,.75,2.46,2.25,.08,"#778278")
    box(0,2.37,0,2.96,.14,2.06,DARK)
    box(0,2.47,0,3.0,.07,2.09,ORANGE)
    box(0,.52,-.72,2.43,.83,.09,GREY)
    for side in (-1,1):
        box(side*1.19,.53,0,.08,.84,1.44,GREY)
        pack.panel(c+side*1.242*r+1.92*Y,-side*t,1.24,.54,pack.sign(f"MP {number:02}"))
    pack.panel(c+.55*Y-.78*t,r,1.90,.57,pack.sign(f"POSTEN  {number:02}"))
    # Person nur als kleine Silhouette hinter der Brüstung.
    for a in (-1,1):
        box(-.22+a*.115,.54,0,.18,.88,.22,ORANGE)
        box(-.22+a*.27,1.21,0,.11,.5,.18,ORANGE)
    box(-.22,1.25,0,.43,.62,.27,ORANGE)
    for y in (1.14,1.38):
        box(-.22,y,-.142,.43,.055,.024,WHITE)
    box(-.22,1.68,0,.205,.25,.21,"#e7bb92")
    box(-.22,1.82,0,.25,.11,.26,WHITE)
    box(-.22,1.78,-.14,.28,.035,.15,WHITE)
    box(.65,1.08,-.43,.035,1.55,.035,DARK)
    box(.74,1.50,-.43,.16,.66,.05,YELLOW)
    pack.count["posten"]+=1


def sicherung(ring,terrain):
    p=Pack("nordschleife_sicherung")
    objs=read(BASE/"nordschleife_objekte.kn5")[2]
    details=read(BUILD/"nordschleife_details/nordschleife_details.kn5")[2]
    signs=cKDTree(np.vstack([m["v"][:,XZ] for m in details if m["name"].startswith("hd_tafel")]))
    trees=cKDTree(np.vstack([m["v"][:,:3].reshape(-1,4,3).mean(1)[:,XZ] for m in objs
                              if m["name"].startswith("ns_baeume")]))
    fixed=cKDTree(np.vstack([m["v"][:,XZ] for m in objs if m["name"].startswith(("ns_haus","ns_bruecke"))]))
    centre=ring[:,10]
    rd=cKDTree(centre[:,XZ])
    rails={}
    for side in "LR":
        starts=np.vstack([m["v"][:,:3].reshape(-1,8,3)[:,4:].mean(1) for m in objs
                          if m["name"].startswith("ns_pfosten_"+side+"_")]).astype(float)
        idx=rd.query(starts[:,XZ])[1]
        rails[side]=starts,idx
    notes=[]
    for number,(start,stop,side) in enumerate(ZONEN,1):
        starts,idx=rails[side]
        use=np.flatnonzero((idx>=start*2)&(idx<stop*2))
        use=use[np.argsort(idx[use])]
        samples=idx[use]
        rail=starts[use]-Y
        outer=unit((ring[samples,0]-ring[samples,-1])*[1,0,1])*(1 if side=="R" else -1)
        along=np.cross(Y,outer)
        fence=rail+outer*.68
        heights=terrain.sample(fence,k=96)
        ok=(np.abs(heights-rail[:,1])<1.25)&(signs.query(fence[:,XZ])[0]>2.5)
        ok&=(fixed.query(fence[:,XZ])[0]>2.5)&(trees.query(fence[:,XZ])[0]>.55)
        # Kandidat für einen ebenen Unterstand mit Abstand zu Schildern, Bäumen und Gebäuden.
        spot=rail+outer*2.35
        valid=ok&(trees.query(spot[:,XZ])[0]>4)&(fixed.query(spot[:,XZ])[0]>6)
        priority=np.argsort(np.abs(samples/2-(start+.37*(stop-start))))
        site=None
        for j in priority:
            if not valid[j]:
                continue
            c=spot[j].copy()
            corners=np.array([c+a*along[j]+b*outer[j] for a in (-1.35,0,1.35) for b in (-.92,0,.92)])
            h=terrain.sample(corners,k=96)
            if not np.isfinite(h).all() or np.ptp(h)>.5 or abs(np.mean(h)-rail[j,1])>.65:
                continue
            c[1]=max(h)+.02
            site=float(samples[j]/2)
            post(p,c,-along[j],number)
            ok[np.abs(samples/2-site)<4]=False
            break
        # Durchgehende Felder hinter der Planke, Lücken an bestehenden Durchlässen.
        fence[:,1]=np.maximum(rail[:,1],heights)
        links=ok[:-1]&ok[1:]&(np.linalg.norm(np.diff(rail,axis=0),axis=1)<2.95)
        links&=(np.abs(np.diff(heights))<.85)
        links&=(np.diff(samples)>0)&(np.diff(samples)<=5)
        length=0.
        for first,end in np.flatnonzero(np.diff(np.r_[False,links,False])).reshape(-1,2):
            if end-first<5:
                continue
            joints=list(range(first,end,2))+[end]
            for j in joints:
                foot=fence[j].copy()
                foot[1]=min(rail[j,1],heights[j])-.34
                high=fence[j]+3.22*Y
                p.box((foot+high)/2,along[j],.086,high[1]-foot[1],.093,GREY)
                # Kurzer nach innen geneigter Überhang.
                p.face([high-.08*along[j],high+.08*along[j],
                        high-.36*outer[j]+.40*Y+.08*along[j],high-.36*outer[j]+.40*Y-.08*along[j]],GREY)
            for a,b in zip(joints,joints[1:]):
                span=np.linalg.norm(fence[b]-fence[a])
                length+=span
                def strand(idx,h,offset=0):
                    return fence[idx]+h*Y-offset*outer[idx]
                for h1,h2,off in ((.49,3.2,0),(3.2,3.60,.36)):
                    corners=[strand(a,h1),strand(b,h1),strand(b,h2,off),strand(a,h2,off)]
                    uv=[[0,0],[span/1.45,0],[span/1.45,(h2-h1)/1.45],[0,(h2-h1)/1.45]]
                    p.face(corners,"draht",uv)
                    p.face(corners[::-1],"draht",uv[::-1])
                    band=[q+Y*w for q,w in zip([corners[3],corners[2],corners[2],corners[3]],[-.035,-.035,.015,.015])]
                    p.face(band,GREY)
                    p.face(band[::-1],GREY)
                p.count["zaunfelder"]+=1
        # Sechs einzeln gegurtete Polster je Zone auf der Fahrbahnseite der Planke.
        distance=np.linalg.norm((rail-ring[samples,0 if side=="R" else -1])[:,XZ],axis=1)
        for j in np.argsort(abs(samples/2-(start+.70*(stop-start)))):
            if j<2 or j+2>=len(rail) or min(distance[j-2:j+3])<1.15 or not links[j-2:j+2].all():
                continue
            for z in range(j-2,j+1):
                for weight in (.25,.75):
                    norm=unit(outer[z]*(1-weight)+outer[z+1]*weight)
                    c=rail[z]*(1-weight)+rail[z+1]*weight-.35*norm+.64*Y
                    r=-np.cross(Y,norm)
                    p.box(c,r,.94,1.02,.36,ORANGE)
                    for x in (-.28,.28):
                        p.box(c+x*r,r,.047,1.04,.38,DARK)
                    p.panel(c-.192*norm+.27*Y,r,.44,.105,WHITE)
                    p.count["polster"]+=1
            break
        notes.append(dict(von=start,bis=stop,seite=side,zaun_m=round(float(length)),posten=site))
    p.count["zaun_m"]=sum(x["zaun_m"] for x in notes)
    (OUT/"standorte.json").write_text(json.dumps(notes,indent=2),encoding="utf8")
    return p

def main():
    OUT.mkdir(exist_ok=True)
    roads=read(BASE/"nordschleife_strecke.kn5")[2]
    ring=np.load(NS/"bau_karte.npz")["V"].reshape(-1,21,3)
    terrain=Height(triangles(read(BASE/"nordschleife_gelaende.kn5")[2]))
    packages=[zufahrt(roads,ring,terrain),sicherung(ring,terrain)]
    report={pack.name:pack.save() for pack in packages}
    (OUT/"ausbau.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
