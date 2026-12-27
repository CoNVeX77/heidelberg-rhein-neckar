"""Stuetzwanddreiecke (1WALL_level), die die Brueckenstufe (Listen "spitz" und "wand" in korr.pkl) flach auf Spurhoehe gezogen hat, in ein befahrbares Netz ueberfuehren.
Sichtbar ist dort Beton, deshalb 1GRASS (nicht 1ROAD); Material und Bild bleiben. Das neue Netz heisst 1GRASS_level_<block>_c0_m0. Wanddreiecke liegen doppelt (beide Wickelrichtungen): die nach oben zeigende
Kopie wird ueberfuehrt, die deckungsgleiche untere Kopie faellt weg. Alles andere bleibt bytegleich.
umtypen(datei, punkte): punkte (n,3) Schwerpunkte in AC am fertigen Stand; bricht ab, wenn ein Punkt sein Dreieckspaar nicht findet.
Aufruf: wandtyp.py liste flach.json -> wandtyp.json {datei: [[x,y,z],...]}   |   wandtyp.py anwenden <ordner>"""
import sys,json,struct,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import kn5_region
def umtypen(datei,punkte):
    b=Path(datei).read_bytes();off=kn5_region._head(b)[4];baum=kn5_region._tree(b,off);P=np.asarray(punkte,float);fertig=np.zeros(len(P),int);neu=[];M=[]
    def lauf(n):
        for c in n["ch"]:
            if c["cls"]==1:lauf(c)
            else:M.append((n,c))
    lauf(baum)
    if any(c["name"].startswith("1GRASS_level_") for _,c in M):raise SystemExit(f"{datei}: schon umgetypt")
    ecken=lambda c:np.frombuffer(c["vb"],np.float32).reshape(-1,11)
    drei=lambda c:np.frombuffer(c["ib"],np.uint16).reshape(-1,3)
    for el,c in M:
        if not c["name"].startswith("1WALL_level"):continue
        v,i=ecken(c),drei(c);T=v[:,:3].astype(float)[i];C=T.mean(1);n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);k=np.zeros(len(T),bool)
        for a,p in enumerate(P):
            j=np.flatnonzero(np.linalg.norm(C-p,axis=1)<.004)
            if not len(j):continue
            o=j[n[j,1]>0]
            if len(j)!=2 or len(o)!=1 or n[o[0],1]<.9*np.linalg.norm(n[o[0]]):raise SystemExit(f"{datei}: Dreieckspaar {p} unerwartet {len(j)} {len(o)}")
            fertig[a]+=1;k[j]=True;neu.append((el,c,v[i[o[0]]]))
        if k.any():i=i[~k];c["ib"]=i.tobytes();c["ni"]=int(i.size)
    if (fertig!=1).any():raise SystemExit(f"{datei}: {int((fertig!=1).sum())} Punkte ohne Dreieck")
    # Material, Texturraster, Sichtweite und Schattenwurf bleiben die der Wand (Beton): das Bild aendert sich nicht, nur der Netztyp. Die untere Kopie entfaellt
    blk=Path(datei).stem;info=[];G={}
    for el,c,E in neu:G.setdefault(id(c),[el,c,[]])[2].append(E)
    for q,(el,c,L) in enumerate(G.values()):
        V=np.concatenate(L).astype(float);f=V[:,:3].reshape(-1,3,3);n=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]);fl=np.linalg.norm(n,axis=1);V[:,3:6]=np.repeat(n/fl[:,None],3,0)
        lo,hi=V[:,:3].min(0),V[:,:3].max(0);m=(lo+hi)/2;layer,lin,lout=struct.unpack_from("<Iff",c["tail"]);ib=np.arange(len(V),dtype=np.uint16)
        el["ch"].append(dict(cls=2,name=f"1GRASS_level_{blk}_c{q}_m0",active=c["active"],flags=c["flags"],nv=len(V),vb=V.astype(np.float32).tobytes(),ni=len(ib),ib=ib.tobytes(),mat=c["mat"],tail=struct.pack("<Iff3ff?",layer,lin,lout,*m.tolist(),float(np.linalg.norm(hi-lo)/2)+.01,c["tail"][-1]!=0)))
        info.append((c["name"],len(L),"m2",round(float(fl.sum()/2),1)))
    o=[];mats=max(c["mat"] for _,c in M)+1;kn5_region._ser(baum,list(range(mats)),o);Path(datei).write_bytes(b[:off]+b"".join(o));return blk,"ueberfuehrt",len(neu),info
def pruefe_rundlauf(datei):
    b=Path(datei).read_bytes();off=kn5_region._head(b)[4];o=[];kn5_region._ser(kn5_region._tree(b,off),list(range(100000)),o);return b[:off]+b"".join(o)==b
if __name__=="__main__":
    if sys.argv[1]=="liste":
        o={}
        for r in json.load(open(sys.argv[2])):
            if not r["n"].split("/")[1].startswith("1WALL_level"):continue
            if r["n"].startswith("block_475_5490"):continue
            c=np.mean(r["t"],0);L=o.setdefault(r["n"].split("/")[0]+".kn5",[])
            if not any(np.linalg.norm(c-p)<.004 for p in L):L.append(c.tolist())
        json.dump(o,open("wandtyp.json","w"),indent=0);print({k:len(v) for k,v in o.items()},sum(map(len,o.values())))
    else:
        if len(sys.argv)>3:print({f:pruefe_rundlauf(Path(sys.argv[2])/f) for f in json.load(open('wandtyp.json'))})
        for f,p in json.load(open("wandtyp.json")).items():print(umtypen(Path(sys.argv[2])/f,p))
