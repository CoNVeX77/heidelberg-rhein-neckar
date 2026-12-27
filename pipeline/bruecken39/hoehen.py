"""Neue Hoehenprofile fuer einzelne Decks, Zufahrten und Strassen unter Bruecken -> profil.pkl. Wird vor allen anderen Korrekturen angewandt.
Eintrag: X (AC, alle 0,5 m), z alt, t neu, w halbe Breite ..., deck (Maske der Brueckenstationen), dick0. Aufruf: hoehen.py tri_alt"""
import messen as m,numpy as np,pickle,sys,json
from scipy.spatial import cKDTree
def glatt(v,n):k=np.hanning(n+2)[1:-1];return np.convolve(np.pad(v,n//2,mode="edge"),k/k.sum(),"valid")[:len(v)]
def kette(i,weit,mitte=None):
    """Achse durch Weg i und seine Fortsetzungen -> s (0 am Weganfang), X, z, Deckmaske, Breite"""
    W=m.G["wege"];w=next(w for w in W if w["id"]==i and w["art"]=="strasse");p=w.get("prof");neu=p is None
    if neu:x,z=map(np.asarray,w["rprof"][:2]);w["prof"]=(np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))],x,z,z)
    q,i0,i1=m.lauf(W,w,None,m.G["ende"],weit=weit)
    if neu:w["prof"]=None
    X=m.AC(q);s=(np.arange(len(q))-i0)*.5;z=np.full(len(q),np.nan);de=np.zeros(len(q),bool);b=np.full(len(q),float(w["w"]));best=np.full(len(q),.45)
    lo,hi=q.min(0)-30,q.max(0)+30
    for u in W:
        if u["art"]!="strasse":continue
        r=(u["prof"][1],u["prof"][2]) if u["bridge"] and u.get("prof") is not None else (u.get("rprof") or (None,None))[:2]
        if r[0] is None or len(r[0])<2:continue
        x=np.asarray(r[0],float)
        if (x.max(0)<lo).any() or (x.min(0)>hi).any():continue
        d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))]
        if d[-1]<.1:continue
        ss,xx=m.dicht(x,.25);zz=np.interp(ss,d,np.asarray(r[1],float));dd,j=cKDTree(xx).query(q);k=dd<best-1e-6;ph=(u["id"]==w["id"]);k|=ph&(dd<.45)&(best>-1);z[k]=zz[j[k]]-100;b[k]=u["w"];best[k]=dd[k] if not ph else -2;de[k]=bool(u["bridge"])
    f=np.isfinite(z);z=np.interp(s,s[f],z[f]);return s,X,z,de,b,w
def eintrag(i,weit,kn,n=17,nur=None,**kw):
    """kn: Stuetzpunkte (s, Hoehe | None = Bestand)"""
    s,X,z,de,b,w=kette(i,weit);K=[(a,float(np.interp(a,s,z)) if h is None else (h(s,z) if callable(h) else float(h))) for a,h in kn];a=np.array(K);t=np.where((s>=a[0,0])&(s<=a[-1,0]),np.interp(s,a[:,0],a[:,1]),z);t2=glatt(t,n);g=(s>a[0,0]-n*.25)&(s<a[-1,0]+n*.25);t=np.where(g,t2,z)
    if nur=="ab":t=np.minimum(t,z)
    if nur=="auf":t=np.maximum(t,z)
    k=np.flatnonzero(abs(t-z)>.004);k=np.arange(max(k[0]-4,0),min(k[-1]+5,len(s)));L=float(w["prof"][0][-1]) if w.get("prof") is not None else 0;o=dict(id=i,dick=np.full(len(k),float(np.clip(.9+.012*min(L,150),.9,2.5))),name=w["name"] or "",X=X[k],s=s[k],z=z[k],t=t[k],b=b[k],deck=de[k],**kw);return o
def stuetz(i,weit,ab,bis):
    s,X,z,de,b,w=kette(i,weit)
    for a in np.arange(ab,bis+.1,4):print("   ",i,a,round(float(np.interp(a,s,z)),2),"Deck" if de[int(np.argmin(abs(s-a)))] else "")
def nachbar(i,weit):
    """Hoehe des Wegs i am naechsten Achspunkt"""
    s,X,z,*_=kette(i,weit);t=cKDTree(X);return lambda p:float(z[t.query(p)[1]])
def linie(i,weit):
    """Achse des Wegs i als (x,z,Hoehe), nur Deck"""
    s,X,z,de,*_=kette(i,weit);return np.c_[X,z][de]
def weglinie(i,weit):
    """Achse des Wegs i samt Zufahrten als (x,z)"""
    s,X,*_=kette(i,weit);return X
def achse(i,weit):s,X,z,*_=kette(i,weit);return (lambda a:X[int(np.argmin(abs(s-a)))]),(lambda a:float(np.interp(a,s,z)))
def gemeinsam(i,j,wi,wj,von,bis,aus0,aus1,f=.5,schritt=4.,**kw):
    """Deck i zwischen von..bis um den Anteil f auf die Hoehe des Nachbardecks j ziehen"""
    p,h=achse(i,wi);q=nachbar(j,wj);return eintrag(i,wi,[(aus0,None)]+[(float(a),h(a)+f*(q(p(a))-h(a))) for a in np.arange(von,bis+.01,schritt)]+[(aus1,None)],n=9,nachbar=True,neben=linie(j,0),naht=weglinie(j,wj),**kw)
def auslauf(i,j,weit,von,ab,kr,bis):
    """Stuetzpunkte: Weg i von "von" bis "ab" auf der Hoehe des Nachbarn j, dann mit gleichmaessiger Kruemmung kr (1/m) auf das Bestandsgefaelle, der restliche Versatz blendet bis "bis" weich aus.
    Bisher lief von dort eine gerade Sehne zum Bestand, das gab am Uebergang eine Kuppe von 7,5 cm in allen Spuren"""
    p,h=achse(i,weit);q=nachbar(j,weit);K=[(float(von-16),None)]+[(float(a),q(p(a))) for a in np.arange(von,ab-.5,2)];y=q(p(ab));K.append((float(ab),y));g=(q(p(ab+1))-q(p(ab-3)))/4;a=float(ab)
    while g>h(a+1)-h(a) and a<ab+20:g-=kr;y+=g+kr/2;a+=1.;K.append((a,y))
    v=y-h(a)
    for r in np.arange(a+1,bis,1.):u=(r-a)/(bis-a);K.append((float(r),h(r)+v*(1-u*u*(3-2*u))))
    return K+[(float(bis),None)]
def kanten():
    """23.12.2026: nebeneinander liegende Decks, die im Bestand eine Laengsstufe hatten. Schalter: hand.json "kanten_aus" (Buchstaben)"""
    aus=json.loads((m.H/"hand.json").read_text()).get("kanten_aus",[]);o=[]
    if "A" not in aus:o+=[gemeinsam(29349986,4474668,45,45,0,280,-40,320,platte=.75),gemeinsam(4474668,29349986,45,45,0,280,-40,320,platte=.75)]
    if "B" not in aus:o+=[gemeinsam(35929665,35929667,45,45,0,52,-40,92,platte=.75),gemeinsam(35929667,35929665,45,45,0,52,-40,92,platte=.75)]
    # Nachbarrampen absenken statt 24377457/24377458 anheben: daneben liegt das Strassenbahndeck
    if "C" not in aus:o.append(eintrag(359948072,75,auslauf(359948072,24377457,75,-14,29,.0038,66),n=9,platte=.3,nachbar=True,neben=linie(24377457,0)))
    if "C2" not in aus:p,_=achse(184156809,60);q=nachbar(24377458,60);o.append(eintrag(184156809,60,[(80,None)]+[(float(a),q(p(a))) for a in np.arange(112,184.1,2)]+[(214,None)],n=9,platte=.3,nachbar=True,neben=linie(24377458,0)))
    if "D" not in aus:
        p,_=achse(402016814,90);q=nachbar(25209837,0);e=eintrag(402016814,90,[(float(a),q(p(a))) for a in np.arange(0,30.1,2)]+[(84,None)],n=9,platte=.3,nachbar=True,neben=linie(25209837,0));k=e["s"]>=-.01
        for z in("X","s","z","t","b","deck","dick"):e[z]=e[z][k]
        o.append(e)
    if "Gabel" not in aus:      # Rampe A 6 / B 535: rechter Ast auf die Hoehe des linken, dessen Deck bleibt liegen
        Z=[]
        for i in(174436943,24223175):
            w=next(w for w in m.G["wege"] if w["id"]==i);r=w["prof"][1:3] if w.get("prof") is not None else w["rprof"][:2];x=np.asarray(r[0],float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];s,xx=m.dicht(x,.25);Z.append(np.c_[m.AC(xx),np.interp(s,d,np.asarray(r[1],float))-100])
        Z=np.vstack(Z);t=cKDTree(Z[:,:2]);p,_=achse(143970833,80);o.append(eintrag(143970833,80,[(0,None)]+[(float(a),float(Z[t.query(p(a))[1],2])-.01) for a in np.arange(4,30.1,2)]+[(62,None)],n=9,nur="auf",platte=.3,nachbar=True,schutz=Z))
    return o
def alle():
    W=m.G["wege"];o=[]
    # Eppelheimer Strasse: Deck und Rampe auf die Hoehe des Nachbardecks, danach gleichmaessig zum Gelaende
    o.append(eintrag(669439097,130,[(24,None),(45.9,11.45),(112,None)],n=33,mauer=True))
    # Auffahrt in Mannheim: beginnt auf der Hoehe des Hauptdecks und faellt dann gleichmaessig
    h=next(w for w in W if w["id"]==1553425660);H=m.AC(h["prof"][1]);s,X,z,de,b,w=kette(1436954383,40);kd=cKDTree(H);g=lambda a:float(h["prof"][2][kd.query(X[int(np.argmin(abs(s-a)))])[1]]-100)
    e=eintrag(1436954383,40,[(a,g(a)-.02) for a in np.arange(0,35,2.)]+[(85,None)],n=9,platte=.3);k=e["s"]>=-.01
    for q in("X","s","z","t","b","deck"):e[q]=e[q][k]
    o.append(e)
    # Rheinfaehre Altrip: Kuppe mit 25 % Gefaelle strecken
    o.append(eintrag(270465949,80,[(-42,None),(-3,6.3),(40,None)],n=33,mauer=True))
    # Bachbruecken, die meterhoch ueber dem Gelaende standen
    o.append(eintrag(172268784,60,[(-5,None),(0,8.85),(5.3,8.95),(34,None)],n=9))
    o.append(eintrag(403435385,60,[(-16,None),(0,85.25),(7.5,85.1),(28,None)],n=9))
    # Roemerstrasse: Delle hinter dem Deckende
    o.append(eintrag(99556787,40,[(8,None),(10.6,13.87),(30,None)],n=9,nur="auf"))
    return o+kanten()
UNTEN=((27021561,60,[(-24,None),(-2,23.1),(12,22.95),(36,None)],25.9),(365410010,40,[(-12,None),(1,26.8),(7,26.8),(22,None)],30.,9),(26152246,40,[(-2,None),(12,33.5),(25,33.5),(38,None)],37.2),(917519405,70,[(-46,None),(-5,5.55),(3,5.55),(36,None)],9.4))
def unten():
    """Strassen unter niedrigen Bruecken tiefer legen, Format wie reparatur.senken()"""
    o=[]
    for i,weit,kn,dach,*n in UNTEN:
        e=eintrag(i,weit,kn,n=n[0] if n else 13,nur="ab");o.append(dict(dach=dach,X=e["X"],z=e["z"],t=e["t"],w=float(e["b"].max()),ids=[i]+dict([(917519405,[101959066])]).get(i,[]),max=float((e["z"]-e["t"]).max()),fuss=True))
    return o
if __name__=="__main__":
    m.lad(roh=True);P=alle();pickle.dump(P,open(m.H/"profil.pkl","wb"))
    for p in P:d=p["t"]-p["z"];print(p["id"],p["name"],"Laenge",round(p["s"][-1]-p["s"][0]),"m, Hub",d.min().round(2),"bis",d.max().round(2),"groesste Steigung vorher",round(float(abs(np.diff(p["z"])).max()*200)),"% neu",round(float(abs(np.diff(p["t"])).max()*200)),"%")
