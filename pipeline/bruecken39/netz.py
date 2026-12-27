"""Netz mit Breiten und Deckprofilen aus dem Kartenbau -> netz.pkl. Nur lesend am Projekt."""
import sys,pickle,time;sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from pathlib import Path
import numpy as np;t0=time.time()
import build,bridges,roads as rd
import hd_b36;hd_b36.hoehen();build._init_worker();print("init",round(time.time()-t0),"s",flush=True)
W=[];F=0
def eintrag(r,art):
    global F
    o={k:r.get(k) for k in("id","hw","kind","name","ref","w","bridge","tunnel","layer","nodes","deck","oneway","lanes","junction")}
    o["art"]=art;o["xy"]=np.asarray(r["xy"],float)
    try:
        if r["bridge"]:s,xy,z,zg=bridges.profile(r);o["prof"]=(np.asarray(s),np.asarray(xy),np.asarray(z),np.asarray(zg))
        elif art=="strasse":
            q=rd.road_profile(r);o["rprof"]=q if isinstance(q,tuple) else None
    except Exception as x:
        F+=1
        if F<4:print("Fehler",art,r["id"],repr(x)[:200],flush=True)
    return o
R=build._W["roads"];L=build.RAILCTX["rails"]
W=[eintrag(r,"strasse") for r in R]+[eintrag(r,"gleis") for r in L]
import rail_bridge_fix
P=Path(__file__).parent/"netz.pkl"
pickle.dump(dict(wege=W,flush=dict(rail_bridge_fix.FLUSH)),open(P,"wb"))
print(len(W),"Wege, Bruecken",sum(bool(w["bridge"]) for w in W),"Fehler",F,round(time.time()-t0),"s")
