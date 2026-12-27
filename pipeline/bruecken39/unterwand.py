"""Stuetzwanddreiecke, die in die untere Fahrspur ragen, flach auf die Fahrbahn legen und die Luecke mit Asphalt schliessen -> unterwand.pkl. Nur lesend auf tri."""
import messen as m,numpy as np,shapely,pickle,json,collections,re
GEL=("1WALL_level","1WALL_kante")
def lauf():
    m.lad();D=json.load(open(m.H/"vorher.json",encoding="utf8"));W={w["id"]:w for w in m.G["wege"] if w["art"]=="strasse"};V=[];F=[];z=collections.Counter();S=set();fall=[]
    for u in D["u"]:
        if u["tunnel"] or not(u["wand"]>.05 or u["loch"]>0 or u["licht"]<1.6):continue
        w=W[u["id"]];r=w.get("rprof")
        if r is None:continue
        X=m.AC(np.asarray(r[0]));Z=np.asarray(r[1])-100;o=m.AC(np.array([[u["e"],u["n"]]]))[0];k=np.hypot(*(X-o).T)<u["l"]/2+14
        if k.sum()<2:continue
        i0,i1=np.flatnonzero(k)[[0,-1]];X=X[i0:i1+1];Z=Z[i0:i1+1];li=shapely.LineString(X);ko=li.buffer(w["w"]*.46,cap_style="flat");T,A,N=m.hol(*(X.min(0)-w["w"]),*(X.max(0)+w["w"]));kk=np.array([x.split("/")[1].startswith(GEL) for x in N],bool)
        if not kk.any():continue
        T=T[kk];sl=np.r_[0,np.cumsum(np.hypot(*np.diff(X,axis=0).T))];n0=len(V)
        for t in T:
            g=shapely.LineString(np.r_[t[:,[0,2]],t[:1,[0,2]]]);h=np.interp(shapely.line_locate_point(li,shapely.points(t[:,[0,2]])),sl,Z)
            if not g.intersects(ko):continue
            hoch=t[:,1]>h+.35;p=shapely.Polygon(t[:,[0,2]])
            if not hoch.any() or not(abs(t[~hoch,1]-h[~hoch])<.35).all() or hoch.all():continue
            ein=p.buffer(.01).intersection(ko).area
            if ein<.15:continue
            key=tuple(np.round(np.sort(t,axis=0).ravel(),2))
            if key in S:continue
            S.add(key);V+=[[*t[a],h[a]-.02] for a in np.flatnonzero(hoch)];q=t.copy();q[:,1]=np.where(hoch,h-.004,t[:,1]);F.append(q);z[u["id"]]+=1
        if len(V)>n0:fall.append((u["id"],u["name"],u["oben"],u["wand"],u["loch"],len(V)-n0))
    pickle.dump(dict(punkte=np.array(V).reshape(-1,4),flaechen=np.array(F).reshape(-1,3,3)),open(m.H/"unterwand.pkl","wb"));print("Stellen",len(fall),"Dreiecke",len(F));[print("  ",f) for f in fall]
if __name__=="__main__":lauf()
