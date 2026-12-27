"""Hoehenkorrekturen an fertigen KN5: A innenliegende Bruestungen versenken, B Fuge an der Uebergangsplatte schliessen, C Stufen am Deckende ausgleichen.
reparatur.py felder <tri> | dateien <Kartenordner> <Ziel>"""
import messen as m,numpy as np,pickle,sys,json,collections,time,re,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
H=m.H;HAND=json.loads((H/"hand.json").read_text()) if (H/"hand.json").exists() else {}
def achse(w):
    s,xy,z,_=w["prof"];t=np.gradient(xy,axis=0);t/=np.maximum(np.hypot(*t.T),1e-9)[:,None];return m.AC(xy),z-100,t*[1,-1],np.c_[-t[:,1],t[:,0]]*[1,-1],s
def feld(a):
    """Stufen an beiden Deckenden einer Strassenbruecke -> Felder"""
    i,dw=a;w=m.G["wege"][i];P,y,ta,q,s=achse(w);b=w["w"];o=[]
    if s[-1]<1:return o
    T,A,N=m.hol(*(P.min(0)-50),*(P.max(0)+50));R=T[A==1]
    for e,(k,d) in enumerate(((0,-1),(len(P)-1,1))):
        if str(w["id"])+"AE"[e] in HAND.get("aus",[]):continue
        lx,i0,i1=m.lauf(m.G["wege"],w,None,m.G["ende"]);X=m.AC(lx);X=X[:i0+1][::-1] if e==0 else X[i1:]    # ab Deckende nach aussen
        if len(X)<8:continue
        X=X[:82];ab=np.arange(len(X))*.5;g=np.gradient(X,axis=0);g/=np.maximum(np.hypot(*g.T),1e-9)[:,None];sg=np.sign(np.c_[-g[:,1],g[:,0]][0]@q[k]) or 1;nq=np.c_[-g[:,1],g[:,0]]*sg
        Q=np.array([-.42,-.25,0,.25,.42])*b;hd=[];ref=np.full((5,len(X)),np.nan)
        for j,qq in enumerate(Q):
            c=P[k]+q[k]*qq;pin=c-g[0]*np.array([.12,.6,1.1])[:,None];pi,yy,_=m.strahl(R,pin);zi=[max([v for v in yy[pi==u] if abs(v-y[k])<.6],default=np.nan) for u in range(3)]
            hd.append(zi[0]+(zi[0]-zi[2])/.98*.12 if np.isfinite(zi).all() else np.nan)
            pi,yy,_=m.strahl(R,X+g*.17+nq*qq);l=y[k]
            for u in range(len(X)):
                c2=[v for v in yy[pi==u] if abs(v-l)<.45]
                if c2:ref[j,u]=l=max(c2)
        ha=[]
        for j in range(5):
            r=ref[j,2:9];u=ab[2:9]+.17;f=np.isfinite(r)
            ha.append(np.polyval(np.polyfit(u[f],r[f],1),0) if f.sum()>=4 else np.nan)
        h=np.array(hd)-np.array(ha);f=np.isfinite(h)
        if f.sum()<3:continue
        h=np.interp(Q,Q[f],h[f]);M=float(abs(h).max())
        if M<.022 or M>.42:
            if M>.42:o.append(dict(id=w["id"],e="AE"[e],gross=round(M,2)))
            continue
        yr=np.nanmedian(ref,axis=0);f=np.isfinite(yr)
        if f.sum()<8:continue
        yr=np.interp(ab,ab[f],yr[f]);Lg=min(max(6.,150*M),ab[-1]);o.append(dict(id=w["id"],e="AE"[e],X=X,g=g,nq=nq,ab=ab,Q=Q,h=h,yr=yr,L=Lg,b=b,M=M))
    return o
def hub(F,V,br=False):
    """Hoehenaenderung fuer Punkte V (n,3) aus den Feldern F"""
    dy=np.zeros(len(V))
    for f in F:
        lo=f["X"].min(0)-f["b"]/2-3;hi=f["X"].max(0)+f["b"]/2+3;c=np.flatnonzero((V[:,0]>lo[0])&(V[:,0]<hi[0])&(V[:,2]>lo[1])&(V[:,2]<hi[1]))
        if not len(c):continue
        p=V[c][:,[0,2]];j=cKDTree(f["X"]).query(p)[1];r=p-f["X"][j];a=f["ab"][j]+(r*f["g"][j]).sum(1);q=(r*f["nq"][j]).sum(1);ref=np.interp(a,f["ab"],f["yr"]);d=V[c,1]-ref
        w=1-np.clip(a/f["L"],0,1);w=w*w*(3-2*w)*np.clip((f["b"]/2+2.8-abs(q))/2.2,0,1);k=(a>(.02 if br else -.35))&(a<f["L"])&(d>-.45)&(d<1.7)
        dy[c]+=np.where(k,w*np.interp(q,f["Q"],f["h"]),0)
    return dy
GELAENDE=("1GRASS","1DIRT","1SAND","1WALL_level","1WALL_kante")
def senken():
    """untere Strassen, die im Bestand ueber den Damm klettern: Laengsprofil auf Durchfahrtshoehe"""
    o=[]
    for i,s0,s1,dach in((147007315,617,661,46.4),):      # dach: Fahrbahn darueber beginnt hier
        w=next(w for w in m.G["wege"] if w["id"]==i and w["art"]=="strasse");xy=np.asarray(w["xy"],float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(xy,axis=0).T))];s=np.arange(s0-8,s1+8.1,.5);X=np.column_stack([np.interp(s,d,xy[:,k]) for k in(0,1)]);r=w["rprof"];rp=np.asarray(r[0]);z=np.array([np.asarray(r[1])[int(np.argmin(np.hypot(*(rp-c).T)))]-100 for c in X]);z=np.convolve(np.pad(z,2,mode="edge"),np.ones(5)/5,"valid")
        e=np.interp(s,[s0,s1],[np.interp(s0,s,z),np.interp(s1,s,z)]);t=np.where((s>s0)&(s<s1),np.minimum(z,e),z);kk=np.hanning(15);t2=np.convolve(np.pad(t,7,mode="edge"),kk/kk.sum(),"valid");t=np.where((s>s0-6)&(s<s1+6),np.minimum(t2,z),z);o.append(dict(dach=dach,X=m.AC(X),z=z,t=t,w=w["w"],ids=[i],max=float((z-t).max())))
    K=pickle.load(open(H/"buckel.pkl","rb"))      # Strassen, die ohne Grund zur Bruecke hochklettern (buckel.py)
    for i,ziel in((183654631,9.),(172428655,9.),(88376393,4.7)):      # Schwabenstrasse und Suedtangente ausprobiert: Stuetzwaende stehen danach frei
        r=K[i];s=np.arange(r["s"][0],r["s"][-1],.5);X=np.column_stack([np.interp(s,r["s"],r["X"][:,k]) for k in(0,1)]);z=np.interp(s,r["s"],r["z"]);h=np.interp(s,r["s"],r["h"]);u=r["u"];f=min(1.,max(0.,ziel-u["licht"])/r["b"]);ab=(z-h)*f;kk=np.hanning(15)
        ab=np.convolve(np.pad(ab,7,mode="edge"),kk/kk.sum(),"valid")*np.clip((s-s[0])/8,0,1)*np.clip((s[-1]-s)/8,0,1);ab[ab<.01]=0;c=float(np.interp(0,s,z));o.append(dict(dach=c+u["licht"]-.4,X=m.AC(X),z=z,t=z-ab,w=u["w"],ids=r["ids"],max=float(ab.max())))
    import hoehen;o+=hoehen.unten()
    return o
BOESCH={147007315:(1.45,1.7),183654631:(0.,6.)}      # Fuss neben dem Fahrbahnrand, Steigung: Hohlweg hat grobe Dreiecke bis in die Spur, am Cahn-Garnier-Ufer stehen Schilder und Gleise dicht daneben
def senke(f,V,nm):
    """Gelaende auf hoechstens Zielhoehe + Boeschung, Fahrbahn auf Zielhoehe"""
    y=V[:,1].copy();d,j=cKDTree(f["X"]).query(V[:,[0,2]]);ab=(f["z"]-f["t"])[j];k=(d<9)&(ab>.01)
    nah=y-f["z"][j]
    if nm.startswith("1WALL_canopy"):k&=nah<2.;y[k]-=ab[k]                      # Fuss der Fluegelwand mitnehmen
    elif f.get("fuss") and nm.startswith(GELAENDE+("1ROAD_block","1ROAD_trk","1ROAD_sw","markings","gutter","fd_")):      # Ortslage: Gelaende und Wege auf Strassenhoehe mitnehmen, alles Hoehere (Mauerkronen, Boeschungen) bleibt
        w=np.clip((9-d)/np.maximum(9-(f["w"]/2+1.5),.1),0,1);k&=nah<.8;y[k]-=(ab*w*w*(3-2*w))[k]
    elif nm.startswith(GELAENDE+("1ROAD_block","1ROAD_trk","1ROAD_sw","markings","gutter","fd_")):    # gleiche Regel fuer alle Netze, sonst reissen gemeinsame Kanten auf
        sp=(d<f["w"]/2+.6)&(abs(nah)<.7);a,b=BOESCH.get(f["ids"][0],(.3,1.7));g=f["t"][j]+np.maximum(d-f["w"]/2-a,0)*b;y2=np.where(sp,np.minimum(y-ab,g+(.12 if a>1 else 9)),np.minimum(y,g))
        if not nm.startswith(GELAENDE):k&=sp|(nm.startswith(("1ROAD_trk","1ROAD_sw","gutter","markings"))&(nah<1.5)&(y<f["dach"]))      # hoehere Fahrbahnen nie ueber die Boeschungsregel
        y[k]=y2[k]
    return y
def profil(f,V,nm):
    """Deck, Zufahrt und Gelaende auf ein neues Hoehenprofil (hoehen.py)"""
    y=V[:,1].copy();X=f["X"];lo=X.min(0)-12;hi=X.max(0)+12;c=np.flatnonzero((V[:,0]>lo[0])&(V[:,0]<hi[0])&(V[:,2]>lo[1])&(V[:,2]<hi[1]))
    if not len(c):return y
    p=V[c][:,[0,2]];d,j=cKDTree(X).query(p);g=np.gradient(X,axis=0);g/=np.maximum(np.hypot(*g.T),1e-9)[:,None];r=p-X[j];a=(r*g[j]).sum(1);q=abs(r[:,0]*-g[j,1]+r[:,1]*g[j,0]);sj=np.arange(len(X))*.5;ss=np.clip(sj[j]+a,0,sj[-1]);z=np.interp(ss,sj,f["z"]);t=np.interp(ss,sj,f["t"]);dl=t-z;h=V[c,1]-z;b=f["b"][j];n=y[c].copy();da=(d<14)&(sj[j]+a>-.3)&(sj[j]+a<sj[-1]+.3)&(abs(dl)>.003)
    dk=f["deck"][j]|f["deck"][np.maximum(j-9,0)]|f["deck"][np.minimum(j+9,len(X)-1)];nb_=bool(f.get("nachbar"));ne_=np.zeros(len(c),bool)
    if f.get("neben") is not None:
        # Ecken am Nachbardeck, die auf dessen Hoehe (Belag, Markierung, Mauerkrone) sitzen, gehoeren diesem und bleiben
        ds,js=cKDTree(f["neben"][:,:2]).query(p);hn=V[c,1]-f["neben"][js,2]
        for l in(0.,1.):ne_|=(ds<q+.6)&(ds<4.3)&(abs(hn-l)<.045)&(abs(hn-l)<=abs(h-l)+1e-4);ne_|=(ds<4.3)&(abs(hn-l)<.03)&(abs(h-l)>.1)
    if nm.startswith("1ROAD_br"):
        if nb_:
            # die Deckplatte reicht hinter das Deckende, wo der Weg schon schmaler sein kann: dort zaehlt die Deckbreite
            b=np.maximum(b,np.max([f["b"][np.clip(j+o_,0,len(X)-1)]*f["deck"][np.clip(j+o_,0,len(X)-1)] for o_ in(-14,-7,0,7,14)],0))
        k=da&dk&(q<b/2+1.);gl=k&(abs(h)<.09)&((not f.get("nachbar"))|(abs(h)<=abs(h-dl)+.001));n[gl]+=dl[gl];pl=k&~gl&(abs(h)<f.get("platte",.75))&~(nb_&((abs(h)<.09)|(abs(h-dl)<.025)));n[pl]=t[pl]-.02
        if f.get("nachbar"):
            # das ferne Ende der Uebergangsplatte liegt bis 7 m hinter dem Deckende, es faehrt mit der Zufahrt mit
            fern=np.zeros(len(j),bool)
            for o_ in(-14,-12,-10,10,12,14):fern|=f["deck"][np.clip(j+o_,0,len(X)-1)]
            fern&=da&~dk&(q<b/2+1.)&(abs(h)<.3)&(abs(h)<=abs(h-dl)+.001);n[fern]+=dl[fern];n[ne_]=V[c,1][ne_]
        if f.get("schutz") is not None:
            # Nachbardeck, das schon auf Zielhoehe liegt, nicht mitbewegen
            SZ_=f["schutz"];ds,js=cKDTree(SZ_[:,:2]).query(p);fs=(ds<3.6)&(abs(V[c,1]-SZ_[js,2])<.02);n[fs]=y[c][fs]
    elif nm.startswith(("bridge_","1WALL_block")):
        k=da&dk&(q<b/2+.75)&(q>b/2-.25);e=np.zeros(len(c),bool)
        for l in(0.,1.):e|=(abs(h-l)<.09)&((not nb_)|(abs(h-l)<=abs(h-l-dl)+.001))
        L=f["dick"][j];e|=abs(h+L)<.12;n[k&e]+=dl[k&e];pf=da&dk&(q<b/2-.25)&(abs(h+L)<.12);n[pf]+=dl[pf]
        # am Deckende laeuft die Platte duenner aus: beim Absenken alles zwischen Unterseite und Deck mitnehmen, sonst liegt es quer in der Spur
        u=da&dk&(dl<0)&(q<b/2+.75)&(h<-.12)&(h>-L-.15)&(n==V[c,1]);n[u]+=dl[u];n[ne_]=V[c,1][ne_]
    elif nm.startswith("1WALL_canopy"):      # Fluegelwand, die nach dem Absenken in der Fahrbahn stuende
        k=(d<14)&(dl<-.05)&(q<b/2+.6)&(V[c,1]>t-.05)&(h<.6);n[k]=t[k]-.1
        if f.get("nachbar"):k=da&(q<b/2)&(h>.05)&(h<.6)&(V[c,1]>t+.05);n[k]=t[k]-.1
    elif nm.startswith(("1ROAD_block","1ROAD_trk","1ROAD_sw","markings","gutter","fd_")+GELAENDE):
        # Gelaende und Wege teilen sich Eckpunkte: beim Absenken fuer beide genau dieselbe Regel
        g=nm.startswith(GELAENDE);w=np.clip((b/2+2.6-q)/1.85,0,1);k=da&(abs(h)<.6)&(q<b/2+2.6);voll=q<b/2+.75;ho=np.where(voll&(not g),dl,np.minimum(dl,.5)*w);n[k]+=np.where(dl<0,dl*w,ho)[k]
        if f.get("nachbar") and nm.startswith(("markings","gutter","fd_")):
            # im Ueberlapp zweier Decks gehoert die Markierung zu dem Deck, auf dem sie liegt, nicht zu beiden
            hm=h-.03;ub=(cKDTree(f["neben"][:,:2]).query(p)[0]<4.3) if f.get("neben") is not None else np.ones(len(c),bool);fr=(da&dk&ub&(abs(hm)>abs(hm-dl)+.001))|ne_;n[fr]=V[c,1][fr]
        if f.get("nachbar"):
            # was schon ueber der neuen Fahrbahn liegt (Spitze der Mittelinsel), beim Anheben nicht noch hoeher schieben
            hz=k&(dl>0)&(h>0);n[hz]=np.maximum(V[c,1][hz],np.minimum(n[hz],t[hz]+.03))
        if f.get("naht") is not None:
            # Boden zwischen zwei Fahrbahnen, die sich auf halber Hoehe treffen: nie unter die gemeinsame Zielhoehe druecken, sonst bleibt an der Naht eine Rinne. Gelaende, Belag, Rinne und Markierung nach derselben Regel
            og=.03 if nm.startswith("markings") else .012 if nm.startswith("gutter") else 0.;nt=k&(cKDTree(f["naht"]).query(p)[0]<q+.8)
            if nm.startswith("gutter"):gr_=nt&~(da&dk&(q<b/2));n[gr_]=(V[c,1]+np.where(dl<0,dl*w,np.minimum(ho,np.maximum(t+.03+og-V[c,1],0))))[gr_]
            s_=nt&(dl<0);n[s_]=np.maximum(n[s_],np.minimum(V[c,1],t+og)[s_])
        ab=da&(dl<0)&(q<b/2+8)&(h<4)&(not nm.startswith(("markings","gutter","fd_")));n[ab]=np.minimum(n[ab],(t+np.maximum(q-b/2-.3,0)/1.7)[ab])
    y[c]=n;return y
def naht_belag(src,n,M,pr):
    """Belag vor und nach den Profilen mit gemeinsamer Naht (hoehen.gemeinsam): Markierungen und Rinnen liegen auf ihm und fahren genau mit ihm mit"""
    if not n.startswith("block_"):
        import kn5_read
        q=Path(src)/("block_"+"_".join(re.findall(r"_(\d+)_(\d+)",n)[0])+".kn5");M=kn5_read.read(q)[2] if q.exists() else []
    X=np.vstack([f["X"][abs(f["t"]-f["z"])>.003] for f in pr if f.get("naht") is not None]);t=cKDTree(X);A=[];B=[]
    for x in M:
        if not x["name"].startswith(("1ROAD_br","1ROAD_block","1ROAD_trk","1ROAD_sw")):continue
        V=x["v"][:,:3].astype(float);i=np.asarray(x["i"]).reshape(-1,3);i=i[(t.query(V[:,[0,2]])[0]<30)[i].any(1)]
        if not len(i):continue
        y=V[:,1].copy()
        for f in pr:y=profil(f,np.c_[V[:,0],y,V[:,2]],x["name"])
        A.append(V[i]);B.append(y[i])
    return (t,np.concatenate(A),np.concatenate(B)) if A else None
def naht_mit(NB,V,nm):
    """neue Hoehe der Markierungs- und Rinnenecken V auf dem Belag NB, nan wo kein Belag darunter liegt"""
    t,A,B=NB;o=np.full(len(V),np.nan);c=np.flatnonzero(t.query(V[:,[0,2]])[0]<7)
    if not len(c):return o
    pi,y0,ti=m.strahl(A,V[c][:,[0,2]]);L=A.copy();L[:,:,1]=B-A[:,:,1]
    # Hub am selben Ort im selben Dreieck: baryzentrisch aus den drei Ecken
    a,b,d=(A[ti,q][:,[0,2]] for q in range(3));p=V[c][pi][:,[0,2]];de=(b[:,1]-d[:,1])*(a[:,0]-d[:,0])+(d[:,0]-b[:,0])*(a[:,1]-d[:,1]);u=((b[:,1]-d[:,1])*(p[:,0]-d[:,0])+(d[:,0]-b[:,0])*(p[:,1]-d[:,1]))/de;v=((d[:,1]-a[:,1])*(p[:,0]-d[:,0])+(a[:,0]-d[:,0])*(p[:,1]-d[:,1]))/de;hu=u*L[ti,0,1]+v*L[ti,1,1]+(1-u-v)*L[ti,2,1]
    og=.012 if nm.startswith("gutter") else .03;ab=abs(V[c][pi,1]-y0-og);k=ab<.07;pi,ab,hu=pi[k],ab[k],hu[k];r=np.lexsort((ab,pi));r=r[np.r_[True,pi[r][1:]!=pi[r][:-1]]] if len(r) else r;y1=u*B[ti,0]+v*B[ti,1]+(1-u-v)*B[ti,2];y1=y1[k];o[c[pi[r]]]=np.clip(V[c[pi[r]],1]+hu[r],y1[r]+.012,y1[r]+.045);return o
_K=None
ECKEN=("1ROAD_block","1ROAD_trk","1ROAD_sw","1GRASS","1DIRT","1SAND")
def datei(a):
    n,src,ziel,nah=a;global _K
    if _K is None:_K=pickle.load(open(nah["k"],"rb"))
    sys.path[:0]=[str(H.parent)];import kn5_read
    raw=bytearray((Path(src)/n).read_bytes());M=kn5_read.read(Path(src)/n)[2];z=collections.Counter()
    F=[_K["felder"][i] for i in nah["f"]];IT=_K["innen"][nah["i"]] if len(nah["i"]) else np.zeros((0,3));PL=_K["platten"][nah["p"]] if len(nah["p"]) else np.zeros((0,3));ki=cKDTree(IT) if len(IT) else None;kp=cKDTree(PL) if len(PL) else None
    HE=_K["hebe"][nah["h"]];kh=cKDTree(HE[:,:3]) if len(HE) else None;SP=_K["spitz"][nah["s"]];ks=cKDTree(SP[:,:3]) if len(SP) else None;block=n.startswith("block_");KE=_K.get("keil")
    if KE is not None:
        e,nn=map(int,(re.findall(r"_(\d+)_(\d+)",n) or [(1,0)])[0]);x0=e*1000-476000;z0=5469000-nn*1000-2000;KE=KE[(KE[:,:,0].max(1)>x0-60)&(KE[:,:,0].min(1)<x0+2060)&(KE[:,:,2].max(1)>z0-60)&(KE[:,:,2].min(1)<z0+2060)]
    SCH=_K.get("schiene")
    if SCH is not None:SCH=SCH[(SCH[:,:,0].max(1)>x0-60)&(SCH[:,:,0].min(1)<x0+2060)&(SCH[:,:,2].max(1)>z0-60)&(SCH[:,:,2].min(1)<z0+2060)]
    PR=[_K["profil"][i] for i in nah.get("pr",[])];NB=naht_belag(src,n,M,PR) if any(f.get("naht") is not None for f in PR) else None
    for x in M:
        nm=x["name"];V=x["v"][:,:3].astype(float);ur=V[:,1].copy()
        if len(nah.get("pr",[])):
            for i in nah["pr"]:V[:,1]=profil(_K["profil"][i],V,nm)
            if NB is not None and nm.startswith(("markings","gutter","fd_")):o_=naht_mit(NB,np.c_[V[:,0],ur,V[:,2]],nm);k=np.isfinite(o_);V[k,1]=o_[k];z["naht_mit"]+=int((abs(o_[k]-ur[k])>1e-4).sum())
            z["profil"]+=int((abs(V[:,1]-ur)>1e-4).sum())
        if block and nah.get("ec"):
            # Fahrbahnecken glaetten (eckglatt.py) und einzelne Ecken an der Speyerer Strasse: nach den Profilen, vor allen Punktlisten
            E_=_K["ecken"]
            if nm.startswith(ECKEN):
                d,j=cKDTree(E_["P"][:,:3]).query(V);k=d<.02;V[k,1]+=E_["P"][j[k],3];z["ecken"]+=int(k.sum())
            for pre in E_["orte"]:
                if nm.startswith(pre):P_=E_["orte"][pre];d,j=cKDTree(P_[:,:3]).query(V);k=d<.004;V[k,1]=P_[j[k],3];z["ecken"]+=int(k.sum())
        if nah.get("ec") and (nm.startswith(("markings","gutter")) or not block):
            c=np.flatnonzero((cKDTree(_K["ecken"]["P"][:,[0,2]]).query(V[:,[0,2]])[0]<9)) if len(V) else []
            if len(c):
                # Markierungen, die schon im Bestand im Belag steckten oder schwebten, auf den Belag setzen
                mk_=nm.startswith("markings")
                L=_K["ecken"]["T"].copy();L[:,:,1]=_K["ecken"]["T"][:,:,3];pi,li,ti=m.strahl(L[:,:,:3],V[c][:,[0,2]]);_,yh,_=m.strahl(_K["ecken"]["T"][:,:,:3],V[c][:,[0,2]]);ab=V[c][pi,1]-yh
                for a_ in np.unique(pi):
                    g=np.flatnonzero((pi==a_)&(abs(ab)<(.45 if mk_ else .3)))
                    if len(g):b_=g[np.argmin(abs(ab[g]))];V[c[a_],1]=yh[b_]+li[b_]+np.clip(ab[b_],.012,.045) if mk_ else V[c[a_],1]+li[b_];z["ecken_mit"]+=int(abs(li[b_])>1e-4)
        y=V[:,1].copy()
        if len(nah.get("pu",[])) and nm.startswith(("1WALL","bridge_","rail_track","1ROAD_bahnsteig","walls_","roof_")):
            PU=_K["punkte"][nah["pu"]];d,j=cKDTree(PU[:,:3]).query(V);k=d<.02;y[k]=PU[j[k],3];z["punkte"]+=int(k.sum())
        if block and ki is not None and nm.startswith(("bridge_","1WALL_block")):
            k=ki.query(V)[0]<.012;y[k]-=1.35;z["innen"]+=int(k.sum())
        if block and ks is not None and nm.startswith(("1GRASS","1DIRT","1SAND","1WALL_level","1WALL_kante","1ROAD_block","1ROAD_trk")):
            d,j=ks.query(V);k=d<.012;y[k]=SP[j[k],3];z["spitz"]+=int(k.sum())
        if block and len(nah["w"]) and nm.startswith(("1WALL_level","1WALL_kante")):      # Stuetzwand aus der unteren Fahrspur, nur die Wand selbst
            WA=_K["wand"][nah["w"]];d,j=cKDTree(WA[:,:3]).query(V);k=d<.012;y[k]=WA[j[k],3];z["wand"]+=int(k.sum())
        if block and kh is not None and nm.startswith(("bridge_","1WALL_block")):
            d,j=kh.query(V);k=d<.012;y[k]+=HE[j[k],3];z["hebe"]+=int(k.sum())
        if block and kp is not None and nm.startswith("1ROAD_br"):
            k=kp.query(V)[0]<.012;y[k]+=.028;z["platte"]+=int(k.sum())
        if nah["n"]:
            for f in _K["senke"]:y2=senke(f,np.c_[V[:,0],y,V[:,2]],nm);z["senke"]+=int((abs(y2-y)>1e-4).sum());y=y2
        if F and not nm.startswith(("walls_","roof","far","fac","wire")):
            d=hub(F,V,br=nm.startswith(("1ROAD_br","bridge_")));y+=d;z["feld"]+=int((abs(d)>1e-4).sum())
        if KE is not None and len(KE) and (nm.startswith(("markings","gutter")) or not block):
            c=np.flatnonzero((V[:,0]>KE[:,:,0].min()-1)&(V[:,0]<KE[:,:,0].max()+1)&(V[:,2]>KE[:,:,2].min()-1)&(V[:,2]<KE[:,:,2].max()+1))
            if len(c):
                L=KE.copy();L[:,:,1]=KE[:,:,3];pi,li,ti=m.strahl(L[:,:,:3],V[c][:,[0,2]]);G2=KE[ti][:,:,1].mean(1)-KE[ti][:,:,3].mean(1);g=abs(y[c][pi]-G2)<.35;dl=np.zeros(len(c));np.maximum.at(dl,pi[g],li[g]);y[c]+=dl;z["keil"]+=int((dl>1e-4).sum())
        if SCH is not None and len(SCH) and block and nm.startswith("rail_steel"):
            # Schienen fahren auf den neuen Uebergangsflaechen (Regel gegen Kuppen) mit, sonst verschwinden sie unter dem Belag. Andere Keile und Ausgleichsflaechen bleiben wie ausgeliefert
            c=np.flatnonzero((V[:,0]>SCH[:,:,0].min()-1)&(V[:,0]<SCH[:,:,0].max()+1)&(V[:,2]>SCH[:,:,2].min()-1)&(V[:,2]<SCH[:,:,2].max()+1))
            if len(c):
                L=SCH.copy();L[:,:,1]=SCH[:,:,3];pi,li,ti=m.strahl(L[:,:,:3],V[c][:,[0,2]]);_,yh,_=m.strahl(SCH[:,:,:3],V[c][:,[0,2]]);g=abs(y[c][pi]-(yh-li))<.35;dl=np.zeros(len(c));np.maximum.at(dl,pi[g],li[g]);y[c]+=dl;z["schiene"]+=int((dl>1e-4).sum())
        neu=y.astype(np.float32);ch=np.flatnonzero(neu!=x["v"][:,1])
        if len(ch):
            B=np.frombuffer(raw,np.uint8,len(V)*44,x["vertex_offset"]).reshape(-1,44).copy();B[ch,4:8]=neu[ch].view(np.uint8).reshape(-1,4);raw[x["vertex_offset"]:x["vertex_offset"]+len(V)*44]=B.tobytes()
    if z["profil"]+z["punkte"]+z["innen"]+z["platte"]+z["feld"]+z["keil"]+z["spitz"]+z["hebe"]+z["senke"]+z["wand"]+z["ecken"]+z["ecken_mit"]+z["schiene"]:(Path(ziel)/n).write_bytes(raw);return n,dict(z)
    return n,None
def auftraege(src,ziel,korr=H/"korr.pkl"):
    """Liste fuer datei(): nur Modelle, in deren Kachel etwas zu tun ist"""
    src,ziel=Path(src),Path(ziel);ziel.mkdir(exist_ok=True,parents=True);K=pickle.load(open(korr,"rb"));J=[]
    for p in sorted(src.glob("block_*.kn5"))+sorted(src.glob("fahrbahndetails_*.kn5")):
        e,n=map(int,re.findall(r"_(\d+)_(\d+)",p.name)[0]);RA=1200;x0,x1=(e*1000-476000-RA),(e*1000-474000+RA);z1,z0=(5469000-n*1000+RA),(5469000-n*1000-2000-RA);inn=lambda A:np.flatnonzero((A[:,0]>x0)&(A[:,0]<x1)&(A[:,2]>z0)&(A[:,2]<z1))      # lange Bruecken ragen weit aus ihrer Kachel
        ke=K.get("keil");hk=ke is not None and bool(((ke[:,:,0].max(1)>x0)&(ke[:,:,0].min(1)<x1)&(ke[:,:,2].max(1)>z0)&(ke[:,:,2].min(1)<z1)).any())
        f=[i for i,q in enumerate(K["felder"]) if (q["X"][:,0].max()>x0)&(q["X"][:,0].min()<x1)&(q["X"][:,1].max()>z0)&(q["X"][:,1].min()<z1)];nah=dict(k=str(korr),f=f,i=inn(K["innen"]),p=inn(K["platten"]),s=inn(K["spitz"]),w=inn(K["wand"]),h=inn(K["hebe"]),n=any(len(inn(np.c_[f["X"][:,0],f["t"],f["X"][:,1]])) for f in K["senke"]),pr=[i for i,f in enumerate(K.get("profil",[])) if len(inn(np.c_[f["X"][:,0],f["t"],f["X"][:,1]]))],pu=inn(K["punkte"]) if "punkte" in K else [],ec="ecken" in K and len(inn(K["ecken"]["alle"]))>0)
        if f or hk or nah["n"] or nah["pr"] or len(nah["pu"]) or nah["ec"] or (p.name[0]=="b" and len(nah["i"])+len(nah["p"])+len(nah["s"])+len(nah["h"])+len(nah["w"])):J.append((p.name,src,ziel,nah))
    if "punkte" in K and (src/"sites.kn5").exists() and K["sites"]:
        l=np.zeros(0,int);J.append(("sites.kn5",src,ziel,dict(k=str(korr),f=[],i=l,p=l,s=l,w=l,h=l,n=False,pr=[],pu=np.arange(len(K["punkte"])))))
    return J
def vor():
    P=pickle.load(open(H/"profil.pkl","rb"));U=pickle.load(open(H/"punkte.pkl","rb"));o=dict(profil=P,punkte=U,sites=True)
    if (H/"ecken.pkl").exists():
        E=pickle.load(open(H/"ecken.pkl","rb"));aus=HAND.get("kanten_aus",[]);P_=np.vstack([v for k,v in E["P"].items() if k not in aus]+[np.zeros((0,4))]);T_=np.concatenate([v for k,v in E["T"].items() if k not in aus]+[np.zeros((0,3,4))]);O_={} if "Speyerer" in aus else {tuple([k]):v for k,v in E["orte"].items()};GR=pickle.load(open(H/"gruben.pkl","rb")) if (H/"gruben.pkl").exists() else {}
        for k,v in GR.items():O_[tuple([k])]=np.vstack([O_[tuple([k])],v]) if tuple([k]) in O_ else v
        o["ecken"]=dict(P=P_,T=T_,orte=O_,alle=np.vstack([P_]+list(O_.values())))
    return o
if __name__=="__main__":
    if "senken" in sys.argv:
        m.lad(roh=True);S=senken();pickle.dump(S,open(H/"senke.pkl","wb"));print("Senken",[(f["ids"][0],round(f["max"],2)) for f in S]);sys.exit()
    if "vorstufe" in sys.argv:      # nur Profile und Einzelpunkte: basis -> rep0
        t0=time.time();l=np.zeros((0,3));K=dict(felder=[],innen=l,platten=l,spitz=np.zeros((0,4)),hebe=np.zeros((0,4)),wand=np.zeros((0,4)),senke=[],**vor());pickle.dump(K,open(H/"korr0.pkl","wb"));shutil.rmtree(H/"rep0",ignore_errors=True);J=auftraege("basis","rep0",H/"korr0.pkl")
        with ProcessPoolExecutor(10) as p:R=[r for r in p.map(datei,J) if r[1]]
        print("Vorstufe",len(J),R,round(time.time()-t0),"s");sys.exit()
    t0=time.time();m.lad();W=m.G["wege"];TE=pickle.load(open(H/"teile.pkl","rb"));AUS=pickle.load(open(H/"ausbau.pkl","rb"))
    sys.argv=[a for a in sys.argv if not a.startswith("tri")]
    if sys.argv[1]=="keil":
        K=pickle.load(open(H/"korr.pkl","rb"));K["keil"]=np.concatenate([np.c_[x["V"],x["li"]][x["T"]] for x in pickle.load(open(H/"keile.pkl","rb"))+(pickle.load(open(H/"glatt.pkl","rb")) if "glatt" in sys.argv else [])]);K["schiene"]=np.concatenate([np.c_[x["V"],x["li"]][x["T"]] for x in (pickle.load(open(H/"glatt.pkl","rb")) if "glatt" in sys.argv else []) if x.get("st")=="weiter5"]+[np.zeros((0,3,4))]);pickle.dump(K,open(H/"korr.pkl","wb"));print("Keildreiecke",len(K["keil"]),"fuer Schienen",len(K["schiene"]))
    elif sys.argv[1]=="felder":
        J=[(r["i"],r["dw"]) for r in TE if r["art"]=="strasse" and r["dw"] and not W[r["i"]]["deck"]];J.sort(key=lambda a:tuple((W[a[0]]["xy"].mean(0)//2000).tolist()))
        with ProcessPoolExecutor(12) as p:F=[f for o in p.map(feld,J,chunksize=8) for f in o]
        gr=[f for f in F if "gross" in f];F=[f for f in F if "gross" not in f and f"{f['id']}{f['e']}" not in HAND.get("felder_aus",[])];I=[];PL=[];ix={r["i"]:r for r in TE}
        for x in AUS:
            w=W[x["i"]];P,y,ta,q,s=achse(w);dw=ix[x["i"]]["dw"];par=ix[x["i"]]["par"]
            for k,sg in enumerate((1,-1)):
                a=x["innen"][k];v=np.r_[True,a[:-1]]&a&np.r_[a[1:],True];E=P+q*sg*dw/2;v|=x["strasse"][k];I.append(np.c_[E[:,0],y+1,E[:,1]][v])
        for r in TE:
            if r["art"]!="strasse" or not r["dw"]:continue
            P,y,ta,q,s=achse(W[r["i"]])
            for k in(0,-1):
                for sg in(1,-1):e=P[k]+q[k]*sg*r["dw"]/2;PL.append([e[0],y[k]-.03,e[1]])
        kl=None
        SZ=np.vstack([x["spitz"] for x in AUS]);sa=np.array(HAND.get("spitz_aus",[]),float).reshape(-1,2);fr_=(cKDTree(sa).query(SZ[:,[0,2]])[0]>.06) if len(sa) else np.ones(len(SZ),bool);print("Spitzen ausgenommen",int((~fr_).sum()));SZ=SZ[fr_];UW=pickle.load(open(H/"unterwand.pkl","rb"))["punkte"] if (H/"unterwand.pkl").exists() else np.zeros((0,4));print("Spitzen",len(SZ),"Senkung m",np.percentile(SZ[:,1]-SZ[:,3],[10,50,90,100]).round(1));HB=np.vstack([x["hebe"] for x in AUS]);print("Unterseiten angehoben",len(HB),np.percentile(HB[:,3],[10,50,90]).round(2));SE=pickle.load(open(H/"senke.pkl","rb"));print("Senken",[round(f["max"],2) for f in SE]);pickle.dump(dict(**vor(),wand=UW,senke=SE,hebe=HB,spitz=SZ,felder=F,innen=np.vstack(I),platten=np.array(PL)),open(H/"korr.pkl","wb"));print("Felder",len(F),"Hub cm",np.percentile([f["M"]*100 for f in F],[10,50,90,100]).round(1),"zu gross",gr,"innen Punkte",sum(map(len,I)),"Platten",len(PL),round(time.time()-t0),"s")
    else:
        J=auftraege(*sys.argv[2:4])
        with ProcessPoolExecutor(10) as p:R=[r for r in p.map(datei,J) if r[1]]
        c=collections.Counter()
        for _,z in R:c.update(z)
        print("Dateien geaendert",len(R),"von",len(J),dict(c),round(time.time()-t0),"s")
