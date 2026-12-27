"""Rand einer Ausgleichsflaeche aus rampe.py glaetten: statt der Rasterkante (0,25 m) feste Linien aus hand.json "stufen_rampe" -> "rand_glatt".
kanten: [{"linie":[[E,N],...], "innen":m, "aussen":m}], Flaeche liegt links der Laufrichtung; rechts davon faellt sie weg, links wird bis "innen" m neu vernetzt (Hoehe = bisherige Haut).
bankett: {"innen":[[E,N],...] Fahrbahnrand/Deckrand, "wand":[[E,N],...] unter der Bruestung, "aussen":[[E,N],...] Stuetzpunkte der Aussenlinie (Spline)}: der gehobene Rand laeuft als gespannte
Flaeche (Membran, nie unter dem Bestand) von innen nach aussen aus; aussen endet sie 4 mm ueber dem Bestand und hat dort eine Schuerze.
rampe (wahlfrei): {"kante":[[E,N,Hoehe AC],...] Deckkante, "innen":[[E,N],...]}: im Vieleck kante + innen steigt die Flaeche als Membran glatt auf die Hoehen der Kante; uebriger Rand = bisherige Haut bzw. Bestand + 4 mm.
Dreiecke ausserhalb dieser Baender bleiben unveraendert. Aufruf: rand_glatt.py <rampe_ein.pkl> <rampe_aus.pkl> <name> [hand.json]"""
import sys,json,pickle,collections,numpy as np,messen as m,shapely
from shapely.geometry import Polygon,LineString
from shapely.ops import unary_union
from scipy.spatial import cKDTree
from scipy.interpolate import splprep,splev
K_="";R_=.125
AC=lambda P:np.asarray(P,float)*[1,-1]+[-476000,5469000]
def bestand(lo,hi):
    """Belag und Boden ohne Keile (tri_k) samt den Keilen und Ausgleichsflaechen aus K; Namen je Dreieck"""
    m.TRI=m.H/"tri_k";m._C.clear();T,A,N=m.hol(*lo,*hi);N=np.array([str(x).split("/")[-1] for x in N]);k=np.isin(A%10,(1,3))&np.array([not x.startswith("1ROAD_bk") for x in N],bool);T,N=T[k],N[k];E=[]
    for f in("keile.pkl","glatt.pkl"):
        for r in pickle.load(open(K_+f,"rb")):
            t=r["V"][r["T"]];q=(t[:,:,0].max(1)>lo[0])&(t[:,:,0].min(1)<hi[0])&(t[:,:,2].max(1)>lo[1])&(t[:,:,2].min(1)<hi[1])
            if q.any():E.append(t[q])
    if E:E=np.concatenate(E);T=np.r_[T,E];N=np.r_[N,np.array(["1ROAD_bk"]*len(E))]
    return T.astype(float),N
def ober(T,P,y,g=1.7):
    """oberste Flaeche naeher als g an der Hoehe y"""
    pi,h,ti=m.strahl(T,np.asarray(P)+[.0004,.0006]);k=abs(h-(y if np.isscalar(y) else y[pi]))<g;o=np.full(len(P),-np.inf);np.maximum.at(o,pi[k],h[k]);return np.where(np.isfinite(o),o,np.nan)
def spline(P,d=.1):
    P=np.asarray(P,float);t,_=splprep(P.T,s=0,k=3);X=np.array(splev(np.linspace(0,1,4000),t)).T;s=np.r_[0,np.cumsum(np.hypot(*np.diff(X,axis=0).T))];n=int(round(s[-1]/d));return np.column_stack([np.interp(np.linspace(0,s[-1],n+1),s,X[:,i]) for i in(0,1)])
def seitlich(L,a):return L.buffer(a,single_sided=True,join_style=2,cap_style=2)
def glaetten(g,x,y0):
    r=x["rand_glatt"];V,F,li=g["V"],g["T"],g["li"];XZ=V[:,[0,2]];lo=XZ.min(0)-3;hi=XZ.max(0)+3;B,BN=bestand(lo,hi)
    D=[Polygon(XZ[t]) for t in F];alt=unary_union(D);Q=[];Z=[]
    for k in r["kanten"]:
        # in AC (z nach Sueden) ist links der Laufrichtung in E/N die rechte Seite; beim Bankett liegt die Fahrbahn rechts von "innen"
        L=LineString(AC(k["linie"]));Q.append(seitlich(L,-k["innen"]));Z.append(seitlich(L,k["aussen"]))
    b=r["bankett"];gi=AC(b["innen"]);wa=AC(b["wand"]);au=spline(AC(b["aussen"]));BP=Polygon(np.r_[gi,au[::-1],wa]) if np.hypot(*(gi[-1]-au[-1]))<np.hypot(*(gi[-1]-au[0])) else Polygon(np.r_[gi,au,wa]);assert BP.is_valid,shapely.is_valid_reason(BP)
    GI=LineString(gi);Q.append(seitlich(GI,b.get("band",.4)));Z.append(Polygon(AC(b["weg"])).difference(Q[-1]))
    Zi=unary_union(Z);Qi=unary_union(Q).difference(Zi);Zi=Zi.union(BP);RP=Polygon();rk=r.get("rampe")
    if rk:rx=AC([q[:2] for q in rk["kante"]]);ry=np.array([q[2] for q in rk["kante"]],float);RK=LineString(rx);RP=Polygon(np.r_[rx,AC(rk["innen"])]);assert RP.is_valid,shapely.is_valid_reason(RP)
    neu=unary_union([alt.difference(Zi),Qi,BP,RP]).buffer(0)
    arb=unary_union([Qi,Zi,RP]);shapely.prepare(arb);kern=np.array([d.intersection(arb).area<1e-7 for d in D]);KP=unary_union([d for d,k in zip(D,kern) if k]);ring=neu.difference(KP.buffer(1e-6)).buffer(0)
    # Ring in 0,125-m-Kaestchen schneiden, am Fahrbahnrand zusaetzlich geteilt; Kaestchen auf dem Raster der Haut
    o=V[np.unique(F[kern])][0,[0,2]];l0=np.floor((np.array(ring.bounds[:2])-o)/R_).astype(int);l1=np.ceil((np.array(ring.bounds[2:])-o)/R_).astype(int);T=[];P=[];shapely.prepare(ring)
    # Schnittlinien: Raster, Fahrbahnrand, dazu im Bankett die Dreieckskanten des Bestands (dann liegt die Flaeche dort nirgends unter einer Gelaendekante)
    x0,z0=o+l0*R_;x1,z1=o+l1*R_;LI=[LineString([(o[0]+i*R_,z0-1),(o[0]+i*R_,z1+1)]) for i in range(l0[0],l1[0]+1)]+[LineString([(x0-1,o[1]+j*R_),(x1+1,o[1]+j*R_)]) for j in range(l0[1],l1[1]+1)]
    LI=shapely.intersection(np.array(LI),ring);E_=B[:,:,[0,2]];q=(E_[:,:,0].max(1)>BP.bounds[0])&(E_[:,:,0].min(1)<BP.bounds[2])&(E_[:,:,1].max(1)>BP.bounds[1])&(E_[:,:,1].min(1)<BP.bounds[3])&(abs(B[:,:,1].mean(1)-y0)<4)
    BK=shapely.intersection(np.array([LineString([t[i],t[(i+1)%3]]) for t in E_[q] for i in range(3)]),BP.intersection(ring));netz_=unary_union([shapely.set_precision(unary_union([*LI,*BK,BP.boundary.intersection(ring.buffer(1e-6)),*([RP.boundary] if rk else []),ring.boundary]),1e-5)])
    for p in shapely.ops.polygonize(netz_):
        if p.area<2e-7 or not ring.contains(p.representative_point()):continue
        for t in shapely.constrained_delaunay_triangles(p).geoms:
            if t.area>1e-8:T.append(np.array(t.exterior.coords)[:3])
    T=np.array(T);W,ix=np.unique(np.rint(T.reshape(-1,2)*2e3).astype(np.int64),axis=0,return_inverse=True);S=ix.reshape(-1,3);W=W/2e3;n_=np.zeros(len(W));np.add.at(n_,ix.ravel(),1);W=np.column_stack([np.bincount(ix.ravel(),T.reshape(-1,2)[:,i])/n_ for i in(0,1)]);S=S[(S[:,0]!=S[:,1])&(S[:,1]!=S[:,2])&(S[:,0]!=S[:,2])]
    a=W[S];f=(a[:,1,0]-a[:,0,0])*(a[:,2,1]-a[:,0,1])-(a[:,1,1]-a[:,0,1])*(a[:,2,0]-a[:,0,0]);S[f>0]=S[f>0][:,::-1]      # Normale nach oben (x,z)
    pts=shapely.points(W);inB=shapely.distance(pts,BP)<4e-4;aufI=shapely.distance(pts,GI)<4e-4;aufA=shapely.distance(pts,LineString(au))<4e-4;frei=inB&~aufI&~aufA;frB=frei.copy();inR=np.zeros(len(W),bool)
    if rk:inR=shapely.distance(pts,RP)<4e-4;aR=shapely.distance(pts,RP.boundary)<4e-4;aK=shapely.distance(pts,RK)<4e-4;frei=frei|(inR&~aR)
    # Hoehe auf der Fahrbahn: bisherige Haut; wo sie nicht (oder nur als Uebergang zum Gehweg) lag, Ausgleichsebene durch die naechsten gueltigen Punkte
    un=shapely.distance(shapely.points(XZ),Zi)<1e-6;gT=~un[F].any(1);hy=np.full(len(W),np.nan);pi,h,_=m.strahl(V[F[gT]],W+1e-6);np.fmax.at(hy,pi,h);gv=np.unique(F[gT]);t=cKDTree(XZ[gv])
    # auf Kanten des Rasters trifft der Strahl knapp daneben: naechster gueltiger Eckpunkt
    d,j=t.query(W);hy=np.where(d<1e-3,V[gv[j],1],hy);fe=np.flatnonzero(~np.isfinite(hy)&~frei&~(aufA&~aufI));d,j=t.query(W[fe],k=14)
    for q,k in enumerate(fe):
        p=XZ[gv[j[q]]]-W[k];w=np.exp(-(d[q]/.35)**2)+1e-9;M=np.c_[np.ones(14),p];hy[k]=np.linalg.lstsq(M*w[:,None]**.5,V[gv[j[q]],1]*w**.5,rcond=None)[0][0]
    bh=ober(B,W,y0);print("   Ring",len(S),"Dreiecke, Ausgleichsebene",len(fe),"weiteste",round(float(d[:,0].max()),2),"m, unveraendert",int(kern.sum()),"von",len(F))
    # Rampe: feste Hoehen auf der Kante, aussen vor der alten Haut Bestand + 4 mm
    if rk:
        sk=np.array([RK.project(shapely.Point(q)) for q in rx]);hy[aK]=np.interp([RK.project(q) for q in pts[aK]],sk,ry);q=aR&~aK&(shapely.distance(pts,alt)>1e-3);hy[q]=bh[q]+.004;q=aR&~aK;hy[q]=np.fmax(hy[q],bh[q]+.004);print("   Rampe Punkte",int(inR.sum()),"Kante",int(aK.sum()))
    # am Fahrbahnrand des Banketts nie unter dem Bestand (Deckecke), hoechstens 6 cm gehoben
    he=(shapely.distance(pts,GI)<.6)&~frei&(bh+.004>hy)&(bh+.004<hy+.06);hy[he]=bh[he]+.004;print("   Deckecke gehoben",int(he.sum()))
    # Bankett: Hindernis = Bestand an den Netzpunkten + 6 mm
    ob=np.full(len(W),-np.inf)
    for dx in(-.003,0,.003):
        for dz in(-.003,0,.003):ob=np.fmax(ob,ober(B,W+[dx,dz],y0))
    ob+=.006
    if rk:ob[inR&(shapely.distance(pts,RK)<.02)]=-np.inf      # der schmale Streifen unter dem Deck
    ka=np.unique(np.sort(np.r_[S[:,[0,1]],S[:,[1,2]],S[:,[2,0]]],1),axis=0);ka=ka[inB[ka].all(1)|inR[ka].all(1)];le=1/np.maximum(np.hypot(*(W[ka[:,0]]-W[ka[:,1]]).T),.01)
    fa=aufA&~aufI;hy[fa]=bh[fa]+.004;hb=np.where(frei,np.fmax(np.nan_to_num(bh,nan=y0),0)+.05,hy);n=len(W);gw=np.bincount(ka[:,0],le,n)+np.bincount(ka[:,1],le,n)
    for it in range(6000):
        s=np.bincount(ka[:,0],le*hb[ka[:,1]],n)+np.bincount(ka[:,1],le*hb[ka[:,0]],n);z=np.where(frei,np.maximum(hb+1.*(s/np.maximum(gw,1e-9)-hb),ob),hb);e=abs(z-hb).max();hb=z
        if e<1e-6:break
    hy=np.where(frei,hb,hy);print("   Bankett Punkte",int(frB.sum()),"Durchlaeufe",it,"am Hindernis",int((hb<=ob+1e-6)[frei].sum()));assert np.isfinite(hy).all(),W[~np.isfinite(hy)][:5]
    l2=np.maximum(np.nan_to_num(hy-bh,nan=9.),0);q=((l2>.6)|((l2>.3)&~inB))&~inR;      # ueber dem Rand des Decks ragt die Haut in die Bruestung: Hub gegen das Deck, nicht gegen den Boden darunter
    l2[q]=li[cKDTree(XZ).query(W[q])[1]];V2=np.c_[W[:,0],hy,W[:,1]]
    # zusammensetzen: unveraenderter Teil mit seinen Werten, Ring verschweisst
    u=np.unique(F[kern]);mp=np.full(len(V),-1);mp[u]=np.arange(len(u));d,j=cKDTree(XZ[u]).query(W);zu=(d<6e-4)&(abs(V[u[j],1]-hy)<.004);ne=np.cumsum(~zu)-1+len(u);iy=np.where(zu,j,ne);VV=np.r_[V[u],V2[~zu]];LL=np.r_[li[u],l2[~zu]];FF=np.r_[mp[F[kern]],iy[S]]
    # Schuerze an den freien Raendern (hoeher als 4 cm ueber dem Bestand, am Bankett ueberall)
    ed=collections.Counter()
    for t in FF:
        for a_,b_ in((t[0],t[1]),(t[1],t[2]),(t[2],t[0])):ed[min(a_,b_),max(a_,b_)]+=1
    ra=neu.boundary;LA=LineString(au);NE=[];S2=[];n0=len(VV)
    for(a_,b_),k in ed.items():
        if k!=1:continue
        p,q=VV[a_],VV[b_]
        if max(ra.distance(shapely.Point(p[[0,2]])),ra.distance(shapely.Point(q[[0,2]])),ra.distance(shapely.Point((p+q)[[0,2]]/2)))>2e-3:continue
        amB=LA.distance(shapely.Point((p+q)[[0,2]]/2))<2e-3
        if max(LL[a_],LL[b_])>.04 or amB:
            i_=n0+len(NE);NE+=[[p[0],p[1]-LL[a_]-(.12 if amB else .05),p[2]],[q[0],q[1]-LL[b_]-(.12 if amB else .05),q[2]]];S2+=[[a_,b_,i_+1],[a_,i_+1,i_],[b_,a_,i_],[b_,i_,i_+1]]
    return dict(g,V=VV,T=FF,li=LL,schuerze=(np.array(NE).reshape(-1,3),np.array(S2,int).reshape(-1,3)),max=float(LL.max()),m2=float(neu.area)),dict(alt=alt,neu=neu,bankett=BP,aussen=au)
if __name__=="__main__":
    ein,aus,name=sys.argv[1:4];x=next(q for q in json.load(open(sys.argv[4] if len(sys.argv)>4 else "hand.json"))["stufen_rampe"] if q["name"]==name);L=pickle.load(open(ein,"rb"));assert len(L)==1;g,z=glaetten(L[0]["g"],x,x["y"]);L[0]["g"]=g;pickle.dump(L,open(aus,"wb"));pickle.dump(z,open(aus.replace(".pkl","_umriss.pkl"),"wb"));print(aus,"Dreiecke",len(g["T"]),"Ecken",len(g["V"]),"Schuerze",len(g["schuerze"][1]),"Flaeche m2 %.1f -> %.1f"%(z["alt"].area,z["neu"].area))
