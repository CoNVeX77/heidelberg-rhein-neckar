"""Leitplanken: ein Teilstück, das durch eine Fahrbahn läuft, wird herausgetrennt (build_motorway_details.split_runs, level_filter).
Künstliche Fälle (A-6-Rampe bei Hockenheim, 467111/5467828). python test_motorway_planken.py"""
import sys;sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,shapely,build_motorway_details as b
def weg(i,xy,w=5.,hw="motorway_link",br=False,tu=False,lay=0):return dict(id=i,line=shapely.LineString(xy),w=w,hw=hw,bridge=br,tunnel=tu,layer=lay)
def lauf(xy,y=0.):xy=np.array(xy,float);return np.column_stack([xy[:,0]-b.ORIGIN_E,np.full(len(xy),y),b.ORIGIN_N-xy[:,1]])
E,N=467000.,5467000.;quer=lauf([(E+x,N) for x in(-12.4,-7.45,-2.49,2.48,7.45,12.4)]);laengs=lauf([(E+3.5,N+y) for y in range(-20,21,5)])
r=weg(1,[(E,N-50),(E,N+50)])
o,c=b.split_runs([quer,laengs],[r]);assert [len(x) for x in o]==[3,3,9] and [q[0] for q in c]==[1],(o,c)
assert abs(o[0][:,0].max()+b.ORIGIN_E-(E-2.49))<1e-6
for a in(dict(br=True),dict(tu=True),dict(hw="footway")):assert not b.split_runs([quer],[weg(1,r["line"].coords,**a)])[1]
n=weg(2,r["line"].coords,w=4.,hw="service")
assert len(b.split_runs([quer],[n],lambda *a:b.BASE_H+.3)[1])==1 and not b.split_runs([quer],[n],lambda *a:b.BASE_H-5)[1]
R=50.;bogen=weg(3,[(E+R*np.cos(t),N+R*np.sin(t)) for t in np.linspace(0,1.5,200)]);innen=lauf([(E+(R-2.3)*np.cos(t),N+(R-2.3)*np.sin(t)) for t in np.arange(0,1.4,5/(R-2.3))])
assert not b.split_runs([innen],[bogen])[1],"Innenkurve zerrissen"
L=shapely.LineString([(E-40,N),(E+40,N)]);T=lambda q:shapely.STRtree([x["line"] for x in q]);f=b.level_filter(L,1,[r],T([r]));assert f(E-5,N) and f(E+5,N) and not f(E+35,N)
assert not b.level_filter(L,0,[r],T([r]))(E-5,N);eigen=weg(4,[(E-60,N+4),(E-20,N+4)],hw="motorway");f=b.level_filter(L,1,[r,eigen],T([r,eigen]));assert f(E-5,N) and not f(E-30,N)
print("kuenstliche Faelle ok")
