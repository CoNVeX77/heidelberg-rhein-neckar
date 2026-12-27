"""basis/ (oder anderer Stand) -> tri/<block>.npz: Dreiecke je 2-km-Block mit Art, Netzname, Sichtbarkeit. Aufruf: dreiecke.py <Kartenordner> <Ziel>"""
import sys,re,os,collections;os.environ["OMP_NUM_THREADS"]="1";sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np,kn5_read as k;from pathlib import Path;from concurrent.futures import ProcessPoolExecutor
O=[Path(a) for a in sys.argv[1].split("+")];X=O[0];Z=Path(sys.argv[2]);wo=lambda f:next((o/f for o in O[::-1] if (o/f).exists()),None)
ART=[("1ROAD",1),("1WALL",2),("1GRASS",3),("1DIRT",3),("1SAND",3),("bk_fuge",0),("bk_",4),("bridge",4),("deck_br",4),("canopy",4),("thb_",4),("ewb_",4),("ew_",4),("alte_",4),("ab_",4),("tunnel",5),("rail_track",6)]
def art(n):return next((a for p,a in ART if n.startswith(p)),0)
def lies(f):
    o=collections.defaultdict(list);N=[]
    for m in k.read(wo(f))[2]:
        a=art(m["name"])
        if not a:continue
        T=m["v"][:,:3][m["i"]];N.append(f[:-4]+"/"+m["name"]);c=T.mean(1)
        be=np.floor((c[:,0]+476000)/1000).astype(int);bn=np.floor((5469000-c[:,2])/1000).astype(int);be-=(be%2==0);bn-=(bn%2)
        for e,n in {*zip(be.tolist(),bn.tolist())}:
            s=(be==e)&(bn==n);o[e,n].append((T[s],a+(0 if m["renderable"] else 10),N[-1]))
    return dict(o)
def teil(a):
    i,F=a;o=collections.defaultdict(list)
    for f in F:
        for b,L in lies(f).items():o[b]+=L
    for (e,n),L in o.items():
        nm=sorted({x[2] for x in L});q={x:j for j,x in enumerate(nm)}
        np.savez(Z/f"{e}_{n}__{i}.npz",t=np.concatenate([x[0] for x in L]).astype(np.float32),a=np.concatenate([np.full(len(x[0]),x[1],np.uint8) for x in L]),m=np.concatenate([np.full(len(x[0]),q[x[2]],np.uint16) for x in L]),n=np.array(nm))
    return sum(len(x[0]) for L in o.values() for x in L)
if __name__=="__main__":
    Z.mkdir(exist_ok=True);[p.unlink() for p in Z.glob("*.npz")];F=re.findall(r"(?mi)^FILE\s*=\s*(\S+\.kn5)",(X/"models_komplett.ini").read_text(errors="replace"))
    F+=["bruecken.kn5" for o in O[1:] if (o/"bruecken.kn5").exists()];fehlt=[f for f in F if not wo(f)];assert not fehlt,(len(fehlt),fehlt[:5])
    F=[f for f in F if not re.match(r"far_|trees|baum|wald",f)];F.sort(key=lambda f:-wo(f).stat().st_size);print(len(F),"Modelle",flush=True)
    with ProcessPoolExecutor(8) as p:print("Dreiecke",sum(p.map(teil,[(i,F[i::96]) for i in range(96)])))
