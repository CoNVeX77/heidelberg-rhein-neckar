"""Seitliche Kante einer Deckplatte oder eines Keils, die eine Verkehrsspur quert: der tiefere Belag davor wird mit der biegesteifen Haut aus glatt.py angerampt.
Eintraege in hand.json "stufen_rampe": name, kante [[E,N],...] (tiefe Seite in Laufrichtung links), y (AC), weg [[E,N,Radius],...] Keile, die entfallen, rand_frei [[E,N,Radius],...] Aussenrand darf frei stehen (Schuerze), rand_glatt: Linien fuer einen glatten Aussenrand, siehe rand_glatt.py.
Aufruf: rampe.py tri_k [name ...] -> rampe_<name>.pkl"""
import sys,json,pickle,itertools,warnings,numpy as np,messen as m,glatt as G,spuren
from scipy.spatial import cKDTree
from scipy import ndimage as nd
from concurrent.futures import ProcessPoolExecutor
AC=lambda P:np.asarray(P,float)*[1,-1]+[-476000,5469000]
def seite(kante,gx,gz):
    """Abstand zur Kante und ob der Punkt auf der tiefen Seite (links in Laufrichtung E/N) liegt"""
    P=np.c_[gx.ravel(),-gz.ravel()];K=np.asarray(kante)*[1,-1];b=np.full(len(P),1e9);s=np.zeros(len(P))
    for i,(p,q) in enumerate(zip(K[:-1],K[1:])):
        d=q-p;L=np.hypot(*d);t=((P-p)@d)/L**2;e=np.clip(t,0,1);r=P-(p+e[:,None]*d);h=np.hypot(*r.T);c=(d[0]*(P-p)[:,1]-d[1]*(P-p)[:,0])/L;k=(h<b-1e-6);b[k]=h[k];s[k]=c[k]
    return b.reshape(gx.shape),(s>0).reshape(gx.shape)
def linien(lo,hi,y0):
    o=[]
    for L in spuren.um((lo+hi)/2,float(np.hypot(*(hi-lo))/2),200.):
        k=np.flatnonzero(((L["X"]>lo+.5)&(L["X"]<hi-.5)).all(1)&(abs(L["y"]-y0)<2.5))
        if len(k)<40:continue
        k=np.arange(k[0],k[-1]+1);n=np.c_[-L["t"][:,1],L["t"][:,0]]
        for q in(-.75,0,.75):o.append((L["n"],q,L["X"][k]+n[k]*q,L["y"][k]))
    return o
TO=[0.]
def wert(h,lo,LI,h0=None):
    """groesstes K, groesster Sprung auf 0,25 m, neue Woelbung ueber dem Umfeld (4 m)"""
    K=S=D=0.;TO[0]=-9.
    for _,q,P,z in LI:
        f=lambda x:nd.map_coordinates(x,[(P[:,0]-lo[0])/G.DS,(P[:,1]-lo[1])/G.DS],order=1,mode="constant",cval=np.nan)
        def kk(y):c=np.zeros(len(y));c[16:-16]=y[:-32]-2*y[16:-16]+y[32:];c[~np.isfinite(c)]=0;return abs(c)
        def ss(y):d=np.diff(y);r=np.nan_to_num(d);e=abs(r-nd.median_filter(r,13));e[~np.isfinite(d)]=0;return e
        y=f(h);y[abs(y-z)>1.6]=np.nan;k=kk(y);s=ss(y);g=np.ones(len(k),bool)
        if h0 is not None:y0=f(h0);y0[abs(y0-z)>1.6]=np.nan;an=abs(np.nan_to_num(y-y0))>.002;g=nd.binary_dilation(an,iterations=18);TO[0]=max(TO[0],float((k.max()-kk(y0).max()))) if an.any() else TO[0];D=max(D,float((k-np.maximum(nd.maximum_filter1d(kk(y0),17),.02)).max()))
        if g.any():K=max(K,float(k[g].max()));S=max(S,float(s[g[:-1]].max()))
    return K,S,D
def vorber(x):
    global D_
    kn=AC(x["kante"]);y=x["y"];p=G.flaechen();rn=x.get("rand",30);lo=kn.min(0)-rn;hi=kn.max(0)+rn;b=p["b"];weg=[]
    for E,N,r in x.get("weg",[]):
        c=AC([[E,N]])[0];weg+=[int(i) for i in np.flatnonzero((b[:,0]<c[0]+r)&(b[:,2]>c[0]-r)&(b[:,1]<c[1]+r)&(b[:,3]>c[1]-r)&(abs(b[:,4]-y)<1.5)) if cKDTree(p["T"][i].mean(1)[:,[0,2]]).query(c)[0]<r]
    T,A,N=G.belag(lo-2,hi+2,set(weg));Ta,Aa,Na=G.belag(lo-2,hi+2,set());k=np.unique(np.concatenate(KW.query_ball_point(np.r_[kn,kn.mean(0)[None]],rn+12)).astype(int));k=k[abs(WY[k]-y)<1.8];mi=kn.mean(0)
    f=G.raster((T,A),N,mi[None],np.array([y]),WP[k],WY[k],WB[k],(lo,hi));fa=G.raster((Ta,Aa),Na,mi[None],np.array([y]),WP[k],WY[k],WB[k],(lo,hi));lo,gx,gz,H,O,ok,loch,dw,jw,sperr,aus,gel,kap=f;Ha=np.where(ok,fa[3],np.nan);Ha=np.where(np.isfinite(Ha),Ha,H)
    d,li=seite(kn,gx,gz);ne=dw>.44*WB[k][jw];sn=G.laengskanten(np.where(ok,H,np.nan),ok,WT[k][jw,0],WT[k][jw,1],ne)
    # die Kante selbst ist fuer die Haut kein Bord: dort nie trennen
    na=d<x.get("naht",1.6);sn=[sn[0]&~(na[1:]|na[:-1]),sn[1]&~(na[:,1:]|na[:,:-1])]
    ra=ok&~nd.binary_erosion(ok,np.ones((3,3)));leer=~ok&~sperr;nz=np.ones((3,3));fe_=nd.binary_dilation(leer&np.isfinite(aus),nz,iterations=2);na_=nd.grey_erosion(np.where(leer&np.isfinite(aus),aus,99.),footprint=np.ones((5,5)));na_=np.where(na_>90,-99.,na_);mehr=np.where(nd.binary_dilation(leer,nz),np.where(fe_,G.RAND_MEHR,G.BANK),np.inf)
    OB=np.where(ra&np.isfinite(Ha),np.maximum(np.maximum(Ha+mehr,np.where(fe_,np.minimum(na_,Ha+G.BANK),-99.)),np.where(np.isfinite(O),O,-99.)),np.inf)
    for E,N_,r in x.get("rand_frei",[]):c=AC([[E,N_]])[0];OB[np.hypot(gx-c[0],gz-c[1])<r]=np.inf
    # gehweg_bankett [[E,N,Radius],...]: dort laeuft der gehobene Rand auch ueber dem Gehweg als Bankett aus (saum kennt das sonst nur auf Gelaende)
    for E,N_,r in x.get("gehweg_bankett",[]):
        c=AC([[E,N_]])[0];nm_=np.array(["1ROAD_sw" in q for q in N],bool);k=np.flatnonzero((nd.binary_dilation(ok,iterations=10)&~ok&~sperr&(np.hypot(gx-c[0],gz-c[1])<r)).ravel());PP=np.c_[gx.ravel(),gz.ravel()];_,(e0,e1)=nd.distance_transform_edt(~ok,return_indices=True);re_=H[e0,e1].ravel()
        pi,h,_=m.strahl(T[nm_|(A==3)],PP[k]+[.0031,.0047]);q=abs(h-re_[k[pi]])<.9;a_=np.full(len(PP),-np.inf);np.maximum.at(a_,k[pi[q]],h[q]);a_=np.where(np.isfinite(a_),a_,np.nan).reshape(ok.shape);j=np.isfinite(a_);gel=np.where(j,a_,gel);aus=np.where(j,np.nan,aus);print("   Gehwegbankett Zellen",int(j.sum()))
    # fest_spur [[Spur, halbe Breite, frei am Spurende m],...]: unbeteiligte Fahrspuren bleiben unveraendert auf dem bisherigen Belag
    fs=np.zeros(ok.shape,bool)
    for nm,br,en in x.get("fest_spur",[]):
        A_=next(v for q,v in spuren.alle().items() if q.startswith(nm))[:,[0,2]];s_,X_=m.dicht(A_,.25);X_=X_[s_<s_[-1]-en] if en>=0 else X_[s_>-en];fs|=(cKDTree(X_).query(np.c_[gx.ravel(),gz.ravel()])[0]<br).reshape(ok.shape)
    # fest_links [[E,N],[E,N]]: alles links dieser Linie bleibt unveraendert (Nachbardeck, Fuge)
    fl=np.zeros(ok.shape,bool)
    if x.get("fest_links"):fl=seite(AC(x["fest_links"]),gx,gz)[1]
    D_=dict(fl=fl,fs=fs,x=x,weg=weg,lo=lo,gx=gx,gz=gz,H=H,O=O,ok=ok,loch=loch,sperr=sperr,aus=aus,gel=gel,kap=kap,Ha=Ha,d=d,li=li,sn=sn,OB=OB,ra=ra,LI=linien(lo,hi,y),mi=mi);return D_
def rechne(a):
    Rt,Rh,lam,fw=a;D=D_;ok,H,O=D["ok"],D["H"],D["O"];warnings.simplefilter("ignore")
    fest=ok&np.where(D["li"],D["d"]>=Rt,D["d"]>=Rh)|(ok&D["fs"]&(fw<=0))|(ok&D["fl"]);r,it,of=G.biegehaut(O,fest|~ok,np.where(ok,H,0.),ok,lam*G.DS**4,schnitt=D["sn"],ob=D["OB"],feder=(D["fs"]*fw) if fw>0 else None);u=np.where(ok,r-H,0.);akt=ok&((u>.004)|(D["loch"]&~fest));lb,n=nd.label(nd.binary_dilation(akt,iterations=2));akt&=np.isin(lb,np.setdiff1d(np.unique(lb[D["d"]<1.]),[0]));F=np.where(akt,np.maximum(r,np.where(D["loch"],-np.inf,H)),np.where(ok&~D["loch"],H,np.nan));return a,(*wert(F,D["lo"],D["LI"],D["Ha"]),TO[0]),float(np.where(akt,u,0).max()),int(akt.sum()),of,r,akt
if __name__=="__main__":
    import stufen_haut
    m.lad();WP,WY,WB,WT=stufen_haut.wege_ref(m.G["wege"]);KW=cKDTree(WP);nur=[a for a in sys.argv[2:]]
    for x in (json.loads(open("versuch.json").read()) if "versuch" in nur else json.loads((m.H/"hand.json").read_text())["stufen_rampe"]):
        if nur and "versuch" not in nur and x["name"] not in nur:continue
        D=vorber(x);print("==",x["name"],"entfallen",D["weg"],"Raster",D["H"].shape,"Linien",len(D["LI"]),"Live K/Sprung",[round(v*100,1) for v in wert(D["Ha"],D["lo"],D["LI"],np.where(D["d"]<9,-9.,D["Ha"]))[:2]],flush=True)
        with ProcessPoolExecutor(2) as ex:R=list(ex.map(rechne,itertools.product(x.get("Rt",(8,12,16,22)),x.get("Rh",(0,3,6,10)),x.get("lam",(2e-4,2e-5)),x.get("feder",(0,)))))
        g=lambda r:r[1][0]+1.*r[1][2]+4*max(0,r[1][1]-.012)+10*max(0,r[1][3]);R.sort(key=g)
        for a,w,u,n,of,_,_ in R[:7]:print("   Rt,Rh,lam",a,"K %.1f Sprung %.1f neu %.1f Tor %.1f cm"%tuple(100*v for v in w),"Hub",round(u*100,1),"m2",n/16,"offen",of)
        a,w,u,n,of,r,akt=R[0];lo_=D["loch"];ok=D["ok"];u=np.where(ok,r-D["H"],0);ok_,akt,C,L=G.saum(ok,akt,np.where(ok,r,-99.),np.where(ok,np.where(lo_,np.maximum(u,.03),u),0),D["Ha"],D["ra"],D["sperr"],D["gel"],D["H"],D["aus"],D["kap"]);g=G.vergroebern(dict(G.netz(D["mi"][None],ok_,akt,C,L,D["gx"],D["gz"]),st="weiter5"))
        # hand.json rand_glatt: Rasterkante durch feste Linien und ein gespanntes Bankett ersetzen (rand_glatt.py)
        if x.get("rand_glatt"):import rand_glatt;g=rand_glatt.glaetten(g,x,x["y"])[0]
        pickle.dump([dict(name=x["name"],weg=D["weg"],g=g,info=dict(stand="ersetzt",a=a,w=w))],open(f"rampe_{x['name']}.pkl","wb"));print("   gewaehlt",a,"Dreiecke",len(g["T"]),"Schuerze",len(g["schuerze"][1]))
