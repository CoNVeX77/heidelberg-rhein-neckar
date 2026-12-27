"""Verkehrsspuren aus ki/fast_lane.aip: Stuecke um einen Ort, alle 0,25 m -> Liste (X[n,2], y, Richtung, Spurnummer, s)"""
import zipfile,numpy as np
AIP=__import__("pathlib").Path(__file__).with_name("ki")/"fast_lane.aip"
_R=None
def alle():
    global _R
    if _R is None:
        z=zipfile.ZipFile(AIP);_R={n:np.frombuffer(z.read(n),"<f4",offset=8).reshape(-1,5)[:,:3].astype(float) for n in z.namelist() if n.endswith(".ai")}
    return _R
def um(c,rad=6.,weit=60.,dy=None,y=None):
    """Spuren, die naeher als rad an c (AC x,z) vorbeifuehren, auf +-weit m laengs"""
    o=[]
    for n,A in alle().items():
        if len(A)<2 or A[:,0].min()>c[0]+rad+20 or A[:,0].max()<c[0]-rad-20 or A[:,2].min()>c[1]+rad+20 or A[:,2].max()<c[1]-rad-20:continue
        s=np.r_[0,np.cumsum(np.hypot(np.diff(A[:,0]),np.diff(A[:,2])))];k=np.r_[True,np.diff(s)>1e-4];s=s[k];A=A[k];q=np.arange(0,s[-1],.25)
        if len(q)<8:continue
        X=np.column_stack([np.interp(q,s,A[:,i]) for i in(0,2)]);Y=np.interp(q,s,A[:,1]);d=np.hypot(*(X-c).T);j=int(np.argmin(d))
        if d[j]>rad or (y is not None and abs(Y[j]-y)>2):continue
        t=np.gradient(X,axis=0);t/=np.maximum(np.hypot(*t.T),1e-9)[:,None];g=abs(q-q[j])<=weit;o.append(dict(n=n,X=X[g],y=Y[g],t=t[g],s=(q-q[j])[g],d=float(d[j])))
    return o
