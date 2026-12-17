"""Brückendecks (mehr als 8 m über Grund) aus den LAS nachlesen -> bruecken.npy"""
import sys;sys.path.append('pylib')
import laspy,numpy as np
from scipy.spatial import cKDTree
a=np.load('analyse.npz');P,s,nn,br=a['Pl'],a['s'],a['nn'],a['bz']
b=P[br];T=cKDTree(b);K=sorted({(int((x+355000+dx)//1000),int((y+5580000+dy)//1000)) for x,y in b for dx in(-8,8) for dy in(-8,8)});out=[]
for e,n in K:
    with laspy.open(f'las/lpolpg_32_{e}_{n}_1_rp.laz') as f:
        for c in f.chunk_iterator(4_000_000):
            x=np.asarray(c.x)-355000;y=np.asarray(c.y)-5580000;w=np.zeros(len(x),bool)
            for lo,hi in((0,0),):
                g=np.unique((b//50).astype(int),axis=0)
            key=lambda u,v:(u//50).astype(int)*100000+(v//50).astype(int);kk=np.unique(np.concatenate([key(b[:,0]+i,b[:,1]+j) for i in(-9,9) for j in(-9,9)]))
            w=np.nonzero(np.isin(key(x,y),kk))[0];d=T.query(np.c_[x[w],y[w]],distance_upper_bound=9)[0];w=w[d<9]
            out.append(np.c_[x[w],y[w],np.asarray(c.z)[w],np.asarray(c.intensity)[w],np.asarray(c.point_source_id)[w],np.asarray(c.classification)[w]])
A=np.concatenate(out);np.save('bruecken.npy',A);print(K,len(A),np.unique(A[:,5],return_counts=True))
d,i=cKDTree(P).query(A[:,:2]);off=((A[:,:2]-P[i])*nn[i]).sum(1)
for q in list(range(1940,2006,6))+list(range(20750,20782,4))+[0,3,6,10]:
    m=(abs(s[i]-q)<1.5)&(abs(off)<3);z=A[m,2];h,e=np.histogram(z,bins=np.arange(z.min(),z.max()+.3,.25));k=np.argsort(-h)[:4];print(q,m.sum(),[(round(float(e[j]),1),int(h[j]),np.unique(A[m,5][(z>=e[j])&(z<e[j]+.25)]).astype(int).tolist()) for j in k])
