import rasterio,numpy as np
from rasterio.windows import from_bounds
from concurrent.futures import ThreadPoolExecutor
K=[tuple(map(int,l.split('_'))) for l in open('kacheln.txt').read().split()]
import itertools;K2=sorted({(e+a,n+b) for e,n in K for a in(-1,0,1) for b in(-1,0,1)})
def f(t):
    e,n=t;u=f'/vsicurl/https://geobasis-rlp.de/data/dop20rgb/current/jp2/dop20rgb_32_{e//2*2}_{n//2*2}_2_rp_2023.jp2';fein=t in K
    try:
        with rasterio.open(u) as r:A=r.read([1,2,3],window=from_bounds(e*1000,n*1000,e*1000+1000,n*1000+1000,r.transform).round_offsets().round_lengths(),out_shape=(3,5000,5000) if fein else (3,1000,1000))
        np.save(f'dop/{e}_{n}.npy',A);return t,A.shape
    except Exception as x:return t,str(x)[:150]
with ThreadPoolExecutor(3) as ex:
    for t,r in ex.map(f,K2):
        if isinstance(r,str):print(t,r,flush=True)
import glob;print(len(glob.glob('dop/*.npy')),'von',len(K2))
