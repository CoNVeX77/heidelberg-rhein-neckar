"""Einzelne Querstufen (hand.json "stufen" [E,N,y in AC]) mit der biegesteifen Haut aus glatt.py ueberziehen: gleiche Mittel wie die Regel gegen Kuppen,
aber von Hand genannte Orte und bewertet auf den Verkehrsspuren (Mitte und +-0,75 m) statt nur auf den Brueckenachsen.
Aufruf: stufen_haut.py tri_k [bild] [name=E,N ...]  -> stufen_neu.pkl (dict ort -> weg, g, info)"""
import sys,json,pickle,numpy as np,messen as m,glatt as G,spuren
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
def spuren_ref(W_,lo,hi,V):
    o=[];B_=G.bezug(lo,hi);t=cKDTree(V);c=(lo+hi)/2;y0=float(np.median(YV[0]))
    for L in spuren.um(c,float(np.hypot(*(hi-lo))/2),200.):
        k=np.flatnonzero(((L["X"]>lo+1)&(L["X"]<hi-1)).all(1)&(abs(L["y"]-y0)<2.5))[::2]
        if len(k)<20:continue
        k=k[np.r_[True,np.cumsum(np.diff(k)!=2)==0]]      # erstes zusammenhaengendes Stueck
        if len(k)<20:continue
        n=np.c_[-L["t"][:,1],L["t"][:,0]]
        for of in(-.75,0,.75):
            P=L["X"][k]+n[k]*of;z=L["y"][k];ca=G.woelb_bezug(B_,P,z);na=t.query(P)[0]<5;o.append((P,z,ca,na,G.stufe_bezug(B_,P,z),False))
    return o
YV=[np.zeros(1)]
G.spuren_ref=spuren_ref
def eine(a):YV[0]=a[1][:,2];return G.kuppe_weg(a)
def wege_ref(W):
    WP=[];WY=[];WB=[];WT=[]
    for w in W:
        if w["art"]!="strasse":continue
        r=(w["prof"][1],w["prof"][2]) if w["bridge"] and w.get("prof") is not None else (w.get("rprof") or (None,None))[:2]
        if r[0] is None or len(r[0])<2:continue
        x=np.asarray(r[0],float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))]
        if d[-1]<.6:continue
        s,xx=m.dicht(x,.5);X=m.AC(xx);t=np.gradient(X,axis=0);t/=np.maximum(np.hypot(*t.T),1e-9)[:,None];WP.append(X);WT.append(t);WY.append(np.interp(s,d,np.asarray(r[1],float))-100);WB.append(np.full(len(s),float(w["w"])))
    return np.vstack(WP),np.concatenate(WY),np.concatenate(WB),np.vstack(WT)
if __name__=="__main__":
    m.lad();hj=json.loads((m.H/"hand.json").read_text());p=G.flaechen();WP,WY,WB,WT=wege_ref(m.G["wege"]);kw=cKDTree(WP);J=[]
    for E,N,y in hj["stufen"]:
        # Umkreis um den Ort: alle Keile und Ausgleichsflaechen, dazu eine kleine Hilfsflaeche wie in stellen()
        x,z=E-476000,5469000-N;b=p["b"];tief=lambda i:cKDTree(p["T"][i].mean(1)[:,[0,2]]);weg={int(i) for i in np.flatnonzero((b[:,0]<x+4.6)&(b[:,2]>x-4.6)&(b[:,1]<z+4.6)&(b[:,3]>z-4.6)&(abs(b[:,4]-y)<1.5)) if tief(i).query([x,z])[0]<4.6}
        while True:
            neu={int(j) for i in weg for j in np.flatnonzero((b[:,0]<b[i,2])&(b[:,2]>b[i,0])&(b[:,1]<b[i,3])&(b[:,3]>b[i,1])&(abs(b[:,4]-b[i,4])<1.5)) if j not in weg and tief(i).query(p["T"][j].mean(1)[:,[0,2]])[0].min()<.3}
            if not neu:break
            weg|=neu
        q=np.array([[x-.6,y-.02,z-.6],[x+.6,y-.02,z-.6],[x+.6,y-.02,z+.6],[x-.6,y-.02,z+.6]]);n=len(p["T"]);p["T"].append(np.array([q[[0,1,2]],q[[0,2,3]]]));p["obj"].append(None);p["b"]=G.kaesten(p["T"]);weg=sorted(weg)+[n]
        V=np.concatenate([p["T"][i].reshape(-1,3) for i in weg]);k=np.unique(np.concatenate(kw.query_ball_point(V[::7][:,[0,2]],40)).astype(int));k=k[(WY[k]>V[:,1].min()-1.8)&(WY[k]<V[:,1].max()+1.8)];PT=np.array([[x,z,y,9.,0.]]);print(E,N,"nimmt",[(i,"Keil" if i<p["n"][0] else "Ausgleich" if i<sum(p["n"]) else "Hilfe") for i in weg],"Wegpunkte",len(k),flush=True);J.append((weg,PT,WP[k],WY[k],WB[k],WT[k],[]))
    with ProcessPoolExecutor(3) as ex:R=list(ex.map(eine,J))
    o=[]
    for (E,N,y),r in zip(hj["stufen"],R):
        print("==",E,N,{k:v for k,v in r["info"].items() if k!="laeufe"} if r else None);[print("    R,rand,ueber,woelb,stufe,breit,it,offen,schadenW,schadenS,ohne,kn",l) for l in (r["info"]["laeufe"] if r else [])];o.append(dict(ort=(E,N,y),n=p["n"],**(r or dict(g=None,weg=[],info={}))))
    pickle.dump(o,open("stufen_neu.pkl","wb"))
