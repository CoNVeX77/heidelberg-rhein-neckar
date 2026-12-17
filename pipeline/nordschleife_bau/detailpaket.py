"""Optisches Detailpaket für die Heidelberger Nordschleife. Aufruf: python -B detailpaket.py
Liest den bestehenden Kartenbau, schreibt nur build/nordschleife_details.
Grundlage: GeoBasis-DE / LVermGeoRP (2025), dl-de/by-2-0, © OpenStreetMap-Mitwirkende.
"""
from pathlib import Path
import json
import sys
import struct
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from scipy.spatial import cKDTree

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE))
from kn5 import KN5
from kn5_read import read
from textures import dds_rgba
from dds import dds_bc1

root = PIPE.parent / "build" / "nordschleife"
out = root.parent / "nordschleife_details"
out.mkdir(exist_ok=True)
kar = root / "karte"
base = np.load(root / "bau_karte.npz")
s = base["s"]
V = base["V"].reshape(len(s), -1, 3)
n, cols = V.shape[:2]
bet = np.load(root / "geo.npz")["BET"]
assert bet.shape == (n, cols-1) and cols == 21
names = np.load(kar / "karten_linie.npz")["name"]
obj = {m["name"]:m["v"][:, :3] for m in read(kar / "nordschleife_objekte.kn5")[2]
       if m["name"].startswith("ns_") and not m["name"].startswith("ns_baeume")}
rng = np.random.default_rng(535)
kn = KN5("nordschleife_details")
up = np.array([0., 1., 0.])
report = {"tafeln":[], "bruecken":[], "beton":[], "abrieb":[], "farbe":[]}
fonts = Path("C:/Windows/Fonts")


def material(name, im, alpha=False):
    """Mipmaps auch bei transparenter Farbe, um Flimmern in der Ferne zu reduzieren."""
    fn = name + ".dds"
    if alpha:
        data = bytearray(dds_rgba(im))
        levels = 1
        while max(im.size) > 1:
            im = im.resize(tuple(max(1, x//2) for x in im.size), Image.Resampling.BOX)
            data.extend(dds_rgba(im)[128:])
            levels += 1
        struct.pack_into("<I", data, 8, 0x2100f)
        struct.pack_into("<I", data, 28, levels)
        struct.pack_into("<I", data, 108, 0x401008)
        data = bytes(data)
    else:
        data = dds_bc1(im)
    kn.add_texture(fn, data)
    kn.add_material(name, "ksPerPixel", dict(ksAmbient=.45, ksDiffuse=.47,
                    ksSpecular=.025, ksSpecularEXP=12., ksEmissive=(0.,0.,0.), ksAlphaRef=0.),
                    dict(txDiffuse=fn), blend=int(alpha), depth=int(alpha))


def text(im, label, box, color, face="ARIALNB.TTF"):
    x,y,w,h = box
    font = ImageFont.truetype(str(fonts / face), 150)
    a,b,c,d = font.getbbox(label)
    tmp = Image.new("L", (c-a+6,d-b+6))
    ImageDraw.Draw(tmp).text((3-a,3-b),label,font=font,fill=255)
    tmp = tmp.resize((w,h),Image.Resampling.LANCZOS)
    im.paste(color,(x,y,x+w,y+h),tmp)


def paint():
    im = Image.new("RGBA",(2048,1024))
    labels = ["NECKAR CREW","HD  06221","VOLLGAS!","KURVENLIEBE","SPÄT DRAN","E I F E L",
              "HEIDELBERG","GIB GUMMI","NORDWIND","HD  ♥  RING","AUF GEHT'S","NACHTRUNDE",
              "BOXENSTOPP?","RHEIN / NECKAR","EINE NOCH!","T 13"]
    for i, label in enumerate(labels):
        tile = Image.new("RGBA",(512,256))
        pen = ImageDraw.Draw(tile)
        color = ["#eee7ce","#efd059","#cddfea","#e68370"][i%4]
        if i%3==0:
            pen.ellipse((41,30,471,227),outline=color,width=6)
        elif i%3==1:
            pen.line([(55,193),(433,185),(378,206)],fill=color,width=7)
        else:
            for j in (0,1,2):
                pen.line([(206+j*37,62),(220+j*37,38)],fill=color,width=7)
        text(tile,label,(75,80,362,92),color,["segoeprb.ttf","arialbi.ttf","comicz.ttf"][i%3])
        tile=tile.rotate(int(rng.integers(-9,10)),Image.Resampling.BICUBIC)
        im.paste(tile,(512*(i%4),256*(i//4)))
    pix=np.array(im)
    wear=gaussian_filter(rng.normal(size=pix.shape[:2]),2)*.7
    pix[:,:,3]=(pix[:,:,3]*np.clip(rng.normal(.68,.24,wear.shape)+wear,0,.92)).astype("u1")
    return Image.fromarray(pix)


def rubber():
    y,x=np.mgrid[:512,:256]
    x=x/256-.5
    streak=np.exp(-((abs(x)-.17)/.075)**2)
    a=(25*np.exp(-(x/.29)**4)+27*streak)*np.sin(np.pi*y/512)**1.35
    a*=np.clip(rng.normal(1,.17,(1,256))+rng.normal(0,.15,x.shape),.25,1.8)
    a[:,:4]=a[:,-4:]=0
    return Image.fromarray(np.dstack([np.full_like(a,c) for c in (21,22,25)]+[a]).astype("u1"))


def concrete():
    im=Image.new("RGBA",(256,1024))
    pen=ImageDraw.Draw(im)
    for i in range(4):
        y=i*256
        pen.rectangle((0,y,255,y+255),fill=(83,75,64,[33,16,43,23][i]))
        pen.line([(0,y+3),(124,y+5),(255,y+3)],fill=(44,39,34,170),width=4)
        pen.line([(0,y+7),(255,y+7)],fill=(247,235,203,100),width=2)
        pen.line([(65*i,y+3),(65*i+7,y+24),(65*i-3,y+42),(65*i+6,y+65)],fill=(50,43,39,98),width=2)
    a=np.array(im)
    x=np.arange(256)
    a[:,:,3]=np.clip(a[:,:,3]+rng.normal(0,9,(1024,256))+43*np.exp(-((abs(x-128)-49)/21)**2),0,220)
    return Image.fromarray(a.astype("u1"))


def overlay(tag, mask, u, v, start, lift, lod):
    """Gleiche Diagonalen wie bau_ns.py, reine Grafik, kein neues ROAD-Netz."""
    row,col=np.nonzero(mask)
    assert len(row) and row.max()+start+1<n
    a=row*cols+col
    ids=np.stack([a,a+cols,a+1,a+1,a+cols,a+cols+1],axis=1)
    used,tri=np.unique(ids,return_inverse=True)
    tri=tri.reshape(-1,3)
    pts=V.reshape(-1,3)[used+start*cols]+up*lift
    q=pts[tri]
    flip=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])[:,1]<0
    tri[flip]=tri[flip,::-1]
    uv=np.c_[u.ravel()[used],v.ravel()[used]]
    kn.add_mesh(f"{tag}_{start}",pts,tri,tag,uv=uv,cast_shadows=False,transparent=True,lod_out=lod)


material("hd_abrieb",rubber(),True)
material("hd_platten",concrete(),True)
material("hd_farbe",paint(),True)
# Überhöhung und Breite beider Betonbänder bleiben exakt erhalten.
for a,b in np.flatnonzero(np.diff(np.r_[False,bet.any(1),False])).reshape(-1,2):
    mask=bet[a:b]
    left=mask.argmax(1)
    right=cols-1-mask[:,::-1].argmax(1)
    u=(np.arange(cols)-np.r_[left,left[-1]][:,None])/np.r_[right-left,right[-1]-left[-1]][:,None]
    v=np.broadcast_to(-(s[a:b+1]-s[a])[:,None]/16,u.shape)
    overlay("hd_platten",mask,u,v,a,.008,125)
    report["beton"].append([round(float(s[a]),1),round(float(s[b]),1)])

# Verlauf aus geglätteter Krümmung, keine Behauptung einer gemessenen Rennlinie.
centre=V[:,10]
direction=np.gradient(centre[:,[0,2]],axis=0)
angle=np.unwrap(np.arctan2(-direction[:,1],direction[:,0]))
bend=gaussian_filter1d(np.gradient(angle),24)
offset=np.clip(90*bend-60*gaussian_filter1d(bend,115),-.54,.54)
for st in (215,380,810,1110,1340,2310,3040,3800,4040,4680,5035,5520,6180,6790,
           7220,7580,7990,8510,8910,9440,10460,11170,11620,11940,12320,13180,
           13500,13850,14230,14550,14940,15600,16040,16410,16910,17220,17530,
           17930,19200,19830,20250,20560):
    a=2*(st-66)
    b=a+200
    u=.5+(offset[a:b+1,None]+.5-np.linspace(0,1,cols))*1.65
    v=np.broadcast_to(np.linspace(1,0,len(u))[:,None],u.shape)
    mask=(np.minimum(u[:-1,1:],u[1:,1:])<1)&(np.maximum(u[:-1,:-1],u[1:,:-1])>0)
    overlay("hd_abrieb",mask,np.clip(u,0,1),v,a,.007,140)
    report["abrieb"].append(st)

for j,st in enumerate((174,262,369,845,879,1224,1450,2318,3107,3752,4090,4760,4990,
        5014,5265,5810,6260,7010,7325,7720,7890,7972,8240,8935,9785,10120,11090,
        11550,11864,11893,11934,11992,12237,12362,13155,13550,13940,14150,14188,
        14242,14268,14324,14347,14545,14908,15183,15582,15935,16230,16650,16925,
        17112,17285,17740,18146,18540,19315,20012,20403,20550,20711)):
    a=2*st
    l=int(rng.integers(1,7))
    w=int(rng.integers(10,15))
    h=int(rng.integers(6,10))
    mask=np.zeros((h,cols-1),bool)
    mask[:,l:l+w]=True
    y,x=np.mgrid[0:h+1,0:cols]
    tile=(j*7)%16
    u=(tile%4+.02+.96*(1-(x-l)/w))/4
    v=(tile//4+.02+.96*(1-y/h))/4
    overlay("hd_farbe",mask,u,v,a,.011,100)
    report["farbe"].append(st)

def board(tag, centre, right, width, height, uv, lod):
    a=right*width/2
    b=up*height/2
    pts=np.array([centre-a-b,centre+a-b,centre+a+b,centre-a+b])
    x,y,X,Y=uv
    kn.add_mesh(tag,pts,[[0,1,2],[0,2,3]],tag,uv=[[x,Y],[X,Y],[X,y],[x,y]],
                cast_shadows=False,lod_out=lod,group=f"{tag}_{int(centre[0]//10)}_{int(centre[2]//10)}")


def axes(i):
    right=V[i,0]-V[i,-1]
    right[1]=0
    right/=np.linalg.norm(right)
    fwd=np.cross(up,right)
    assert np.dot(fwd,centre[(i+1)%n]-centre[i])>0
    return right,fwd


def metal(c,right,width,height):
    # Gekreuzte Flächen für Schilderpfosten, beidseitig.
    for d in (right,-right,np.cross(right,up),np.cross(up,right)):
        board("hd_metall",c,d,width,height,(0,0,1,1),250)


material("hd_metall",Image.new("RGB",(16,16),(116,127,129)))
# Schilder nur an gebauten Pfosten rechts. Schildinnenseite bleibt hinter der Planke.
posts=np.vstack([v.reshape(-1,8,3)[:,4:].mean(1) for key,v in obj.items() if key.startswith("ns_pfosten_R_")])
tree=cKDTree(posts[:,[0,2]])
atlas=Image.new("RGB",(2048,2048),(19,34,41))
entries=[]
used_posts=[]
for j in np.flatnonzero(names[1:]!=names[:-1])+1:
    name=str(names[j]).removeprefix("Nordschleife ")
    if name=="Nordschleife" or name in [a[1] for a in entries]:
        continue
    entries.append((max(95,int(j)*5-45),name))
entries.extend((km*1000,f"KM {km:02}") for km in range(1,21))
assert len(entries)<=64
for j,(st,label) in enumerate(entries):
    km=label.startswith("KM ")
    for shift in (0,-12,12,-24,24):
        i=2*(st+shift)
        right,fwd=axes(i)
        dist,idx=tree.query(V[i,0,[0,2]]+right[[0,2]]*3)
        p=posts[idx].astype(float)
        if dist<6 and abs(p[1]-V[i,0,1]-1)<1.65 and all(np.linalg.norm(p-old)>8 for old in used_posts):
            break
    else:
        raise ValueError(f"Kein freier Pfosten: {label}")
    used_posts.append(p)
    tile=Image.new("RGB",(512,128),(20,38,43) if not km else (28,43,60))
    pen=ImageDraw.Draw(tile)
    pen.rounded_rectangle((7,7,504,120),radius=8,outline="#e3e7d9",width=4)
    accent="#eeb536" if km else "#7addad"
    pen.polygon([(18,19),(45,19),(28,108),(18,108)],fill=accent)
    text(tile,label.upper(),(60,30,min(414,42*len(label)),68),"#f8f6e5")
    x,y=(j%4)*512,(j//4)*128
    atlas.paste(tile,(x,y))
    w,h=(1.34,.42) if km else (2.65,.66)
    c=p+right*(w/2+.18)+up*1.03
    metal(c-up*2.15,right,.085,4.3)
    board("hd_metall",c+fwd*.03,-right,w,h,(0,0,1,1),250)
    board("hd_tafel",c,right,w,h,((x+3)/2048,(y+3)/2048,(x+509)/2048,(y+125)/2048),220)
    report["tafeln"].append([label,round(st+shift+float(np.dot(p-V[i,0],fwd)),1)])
material("hd_tafel",atlas)
banner=Image.new("RGB",(2048,512))
for j,(key,st,title) in enumerate([("steg_t13",5.5,"T13    /    NORDSCHLEIFE"),
                                    ("bruecke_aremberg",4093.5,"AREMBERG"),
                                    ("schild_doettinger",18115.5,"DÖTTINGER HÖHE"),
                                    ("bruecke_antonius",19845.3,"ANTONIUSBUCHE")]):
    right,fwd=axes(int(st*2))
    pts=obj["ns_"+key].astype(float)
    c=(pts.max(0)+pts.min(0))/2-fwd*(np.ptp(pts@fwd)/2+.035)
    w=min(np.ptp(pts@right)-.25,18.5)
    h=np.ptp(pts[:,1])-.08
    tile=Image.new("RGB",(2048,128),(17,31,42))
    pen=ImageDraw.Draw(tile)
    for k in range(5):
        x=24+k*48
        for dx in (x,2048-x-32):
            pen.polygon([(dx+31,8),(dx+59,8),(dx+12,120),(dx-16,120)],
                        fill=["#db4055","#f9bf40","#eceddd","#89baba","#487585"][k])
    text(tile,"HD",(307,24,128,80),"#f6ba41","arialbi.ttf")
    pen.line((479,22,479,106),fill="#79909e",width=4)
    text(tile,title,(546,25,min(1180,len(title)*82),78),"#f7f5e9","arialbi.ttf")
    banner.paste(tile,(0,j*128))
    board("hd_bruecke",c,right,w,h,(0,(j*128+2)/512,1,(j*128+126)/512),580)
    report["bruecken"].append([title,st])
material("hd_bruecke",banner)
kn.flush_groups(cell=100000.)
file=out/"nordschleife_details.kn5"
kn.write(file)
textures,mats,meshes,_=read(file)
assert len(mats)==len(textures)==6
assert len(report["beton"])==2 and len(report["bruecken"])==4
assert len({m["name"] for m in meshes})==len(meshes)
for m in meshes:
    assert not m["name"][0].isdigit() and not m["cast_shadows"]
    assert np.isfinite(m["v"]).all() and m["i"].max()<len(m["v"])
    assert 0<m["lod_out"]<=580
    assert m["transparent"] == (mats[m["mat"]]["name"] in ("hd_farbe","hd_abrieb","hd_platten"))
report["meshes"]=len(meshes)
report["dreiecke"]=sum(len(m["i"]) for m in meshes)
report["bytes"]=file.stat().st_size
(out/"details.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
print({k:len(v) if isinstance(v,list) else v for k,v in report.items()})

