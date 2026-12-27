"""Was das Auto spuert: oberste Fahrbahnflaeche laengs jeder Brueckenspur, 60 m vor bis 60 m hinter dem Deck.
Je Bruecke und Spur: groesste Woelbung auf 4 m Basis (y(s-4)-2y(s)+y(s+4), m) und groesster Sprung auf 0,5 m. Aufruf: xr_buckel.py <tri> -> buckel_<tri>.json"""
import sys,json,numpy as np,messen as m
from multiprocessing import Pool
def eine(i):
    try:
        w=W[i];q,i0,i1=m.lauf(m.G["wege"],w,None,m.G["ende"],weit=60);X=m.AC(q);z=np.interp(np.clip((np.arange(len(q))-i0)*.5,0,w["prof"][0][-1]),w["prof"][0],w["prof"][2])-100
        t=np.gradient(X,axis=0);t/=np.maximum(np.hypot(*t.T),1e-9)[:,None];n=np.c_[-t[:,1],t[:,0]];b=float(w["w"]);T,A,N=m.hol(*(X.min(0)-b),*(X.max(0)+b));S=(A==1)|(A==11);T=T[S];o={}
        if not len(T):return i,None
        for of in(-.3,-.15,0,.15,.3):
            P=X+n*of*b;pi,h,_=m.strahl(T,P+[.0031,.0047]);y=np.full(len(P),np.nan);g=abs(h-z[pi])<1.6
            np.fmax.at(y,pi[g],h[g])
            if np.isfinite(y).sum()<20:continue
            c=np.full(len(y),0.);c[8:-8]=y[:-16]-2*y[8:-8]+y[16:];c[~np.isfinite(c)]=0;d=np.abs(np.diff(y));d[~np.isfinite(d)]=0;k=int(np.argmax(np.abs(c)));j=int(np.argmax(d))
            o[str(of)]=dict(c=round(float(abs(c[k])),3),cv=round(float(c[k]),3),co=[round(float(P[k,0]+476000),1),round(float(5469000-P[k,1]),1)],d=round(float(d[j]),3),do=[round(float(P[j,0]+476000),1),round(float(5469000-P[j,1]),1)],y=[round(float(v),3) if np.isfinite(v) else None for v in y[::2]],i0=i0//2,i1=i1//2)
        return i,dict(name=w["name"] or "",hw=w.get("hw",""),sp=o)
    except Exception as e:return i,repr(e)
m.lad();W={w["id"]:w for w in m.G["wege"] if w["art"]=="strasse" and w.get("prof") is not None}
if __name__=="__main__":
    I=sorted(W) if len(sys.argv)<3 else [int(a) for a in sys.argv[2:]];R={};F=0
    with Pool(6) as p:
        for i,o in p.imap_unordered(eine,I,8):
            if isinstance(o,dict):R[i]=o
            elif o is not None:F+=1;print(i,o)
    json.dump(R,open(f"buckel_{sys.argv[1]}.json","w"));print(sys.argv[1],"Bruecken",len(R),"Fehler",F)
