"""Je Kachel: Boden (2) bis 30 m um die Achse, übrige Punkte bis 16 m um die Achse (<8 m über Grund), Höchstwerte je 1-m-Zelle."""
import sys,os,glob;sys.path.append('pylib')
import laspy,numpy as np,rasterio
from concurrent.futures import ProcessPoolExecutor
def job(k):
    from scipy.spatial import cKDTree
    from scipy import ndimage
    from ring import achse
    if os.path.exists(f'punkte/{k}.npz'):return k,'da'
    e,n=map(int,k.split('_'));X=achse()[0];b=(X[:,0]>e*1000-60)&(X[:,0]<e*1000+1060)&(X[:,1]>n*1000-60)&(X[:,1]<n*1000+1060);T=cKDTree(X[b])
    with rasterio.open(glob.glob(f'dgm/dgm1_32_{k}_1_rp_*.tif')[0]) as r:D=r.read(1)[::-1]
    top=np.full((1000,1000),-1e9,'f4');bo,ob=[],[]
    with laspy.open(f'las/lpolpg_32_{k}_1_rp.laz') as f:
        for c in f.chunk_iterator(4_000_000):
            x,y,z=np.asarray(c.x),np.asarray(c.y),np.asarray(c.z);cl=np.asarray(c.classification);ix,iy=(x-e*1000).astype(int).clip(0,999),(y-n*1000).astype(int).clip(0,999)
            m=cl!=2;np.maximum.at(top,(iy[m],ix[m]),z[m].astype('f4'));hg=z-D[iy,ix]
            # grob vorfiltern über 10-m-Zellen
            w=np.nonzero(G10(T,e,n)[iy//10,ix//10]&((cl==2)|((hg<8)&(hg>-3))))[0]
            d=T.query(np.c_[x[w],y[w]],distance_upper_bound=30)[0];q=(d<30)&((cl[w]==2)|(d<16));w=w[q];A=np.c_[x[w]-355000,y[w]-5580000,z[w],np.asarray(c.intensity)[w],np.asarray(c.point_source_id)[w],cl[w]]
            bo.append(A[A[:,5]==2][:,:5]);ob.append(A[A[:,5]!=2][:,:5])
    np.savez(f'punkte/{k}.npz',boden=np.concatenate(bo),ob=np.concatenate(ob),top=top);return k,sum(map(len,bo)),sum(map(len,ob))
_c={}
def G10(T,e,n):
    if not _c:
        g=np.arange(5,1000,10);xx,yy=np.meshgrid(g,g);_c[0]=(T.query(np.c_[xx.ravel()+e*1000,yy.ravel()+n*1000])[0]<38).reshape(100,100)
    return _c[0]
if __name__=='__main__':
    K=open('kacheln.txt').read().split()
    with ProcessPoolExecutor(4,max_tasks_per_child=1) as ex:
        for r in ex.map(job,K):print(*r,flush=True)
