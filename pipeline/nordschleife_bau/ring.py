"""Geschlossene Achse der Nordschleife aus OSM (Fahrtrichtung), 0,5-m-Schritte, Start an T13. """
import json,math,numpy as np,networkx as nx
from achse import W,glatt,normale
from scipy import ndimage
def graph():
    G=nx.DiGraph();d=json.load(open('../nordschleife_plan/ns.json',encoding='utf-8'));bad=('Boxen','Anbindung','Sprint','Rally','Müllen','Variante')
    for w in d['elements']:
        if any(b in w['tags'].get('name','') for b in bad):continue
        g=[W.transform(p['lon'],p['lat']) for p in w['geometry']];g=[(round(a,2),round(b,2)) for a,b in g]
        for a,b in zip(g,g[1:]):G.add_edge(a,b,weight=math.dist(a,b),w=w)
    return G
def roh():
    G=graph();near=lambda la,lo:min(G,key=lambda p:math.dist(p,W.transform(lo,la)))
    A,B=near(50.337751,6.951275),near(50.3744278,6.9869267)
    p=nx.shortest_path(G,A,B,weight='weight')+nx.shortest_path(G,B,A,weight='weight')[1:]
    return np.array(p),[G.edges[a,b]['w'] for a,b in zip(p,p[1:])]
def achse(ds=.5):
    P,w=roh();s=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))];n=int(round(s[-1]/ds));q=np.arange(n)*s[-1]/n
    X=np.c_[np.interp(q,s,P[:,0]),np.interp(q,s,P[:,1])];X=np.c_[ndimage.gaussian_filter1d(X[:,0],5,mode='wrap'),ndimage.gaussian_filter1d(X[:,1],5,mode='wrap')]
    return X,q,s,w
