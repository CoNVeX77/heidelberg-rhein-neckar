import json,math,numpy as np
from pyproj import Transformer
from scipy import ndimage
W=Transformer.from_crs(4326,25832,always_xy=True)
def roh():
    d=json.load(open('../nordschleife_plan/ns.json',encoding='utf-8'));P=[]
    for nm in('Mutkurve','Klostertal','Steilstrecke','Karussell','Hohe Acht'):
        w=[w for w in d['elements'] if w['tags'].get('name')==nm][0]
        g=[W.transform(p['lon'],p['lat']) for p in w['geometry']];P+=g if not P else g[1:]
    return np.array(P)
def dicht(P,ds=.5):
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))];q=np.arange(0,s[-1],ds);return np.c_[np.interp(q,s,P[:,0]),np.interp(q,s,P[:,1])]
def glatt(P,sig): return np.c_[ndimage.gaussian_filter1d(P[:,0],sig,mode='nearest'),ndimage.gaussian_filter1d(P[:,1],sig,mode='nearest')]
def normale(P):
    t=np.gradient(P,axis=0);t/=np.hypot(*t.T)[:,None];return t,np.c_[-t[:,1],t[:,0]]   # links positiv
def osm():
    P=dicht(glatt(dicht(roh()),5));a=np.hypot(*(P-[356560,5582068]).T).argmin();b=np.hypot(*(P-[356985,5582028]).T).argmin();return dicht(P[a:b])
