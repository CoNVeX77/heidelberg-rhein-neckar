"""An schrägen Traufen nur vollständige Fenster zeichnen. Wandebene und Umriss bleiben erhalten."""
import numpy as np
import shapely as sh
import struct

def layout(plane,base,high,cols,dx,ustart,hit,local):
    # Wähle eine einheitliche Geschosshöhe. Fenster unterm First nur mit
    # ausreichend Platz für Rahmen, Fensterbank und die beiden Klappläden.
    from scipy.optimize import linear_sum_assignment
    best=None
    for dy in sorted(set([float(np.clip(high/max(1,round(high/3)),2.56,3.65)),3.,2.85,3.15,2.7,3.4,2.56,3.6])):
        slots=[]
        rows=int(np.ceil(high/dy))
        for r in range(rows):
            for c in range(cols):
                x=(c+.5-ustart)*dx
                if plane.covers(sh.box(x-.36*dx,base+(r+.24)*dy,x+.36*dx,base+(r+.81)*dy)):
                    slots.append((c,r))
        if len(slots)<len(hit):continue
        loss=0.
        if len(hit):
            old=np.column_stack((local[:,0]/dx+ustart-.5,local[:,1]/dy-.53))
            costs=np.sum((old[:,None,:]-np.array(slots)[None,:,:])**2,axis=2)
            a,b=linear_sum_assignment(costs)
            loss=costs[a,b].sum()+costs[a,b].max()
        score=abs(dy-3)*2.1+loss-1.05*len(slots)/max(1,cols)
        if best is None or score<best[0]:best=(score,dy,slots)
    if best is None:raise ValueError(('Zu wenige vollständige Lichtplätze',len(hit),cols,high))
    return best[1:]

def split(poly,k,b):
    lo=[];hi=[]
    for a,z in zip(poly,poly[1:]+poly[:1]):
        if a[k]<=b:lo.append(a)
        if a[k]>=b:hi.append(a)
        if (a[k]-b)*(z[k]-b)<0:
            p=a+(z-a)*((b-a[k])/(z[k]-a[k]))
            p[k]=b
            lo.append(p);hi.append(p)
    return lo,hi

def cells(tris,allowed,cols):
    # Schneide nur an den Texturkachelgrenzen. Blinde Felder nutzen den
    # seitlichen Putzstreifen desselben Materials, auch bei Dunkelheit.
    fragments=[]
    for tri in tris:
        pieces=[list(tri)]
        for k in (7,6):
            edges=range(int(np.floor(tri[:,k].min()))+1,int(np.ceil(tri[:,k].max())))
            for b in edges:
                parts=[]
                for p in pieces:
                    if min(v[k] for v in p)<b<max(v[k] for v in p):parts.extend(split(p,k,b))
                    else:parts.append(p)
                pieces=parts
        for p in pieces:
            t=np.array(p)
            u,v=t[:,6:8].mean(axis=0)
            col=min(cols-1,max(0,int(np.floor(u))))
            row=int(np.floor(-v))
            if (col,row) not in allowed:
                t[:,6]=.038+.055*(t[:,6]-np.floor(u))
            for j in range(1,len(t)-1):
                f=t[[0,j,j+1]].astype('<f4')
                if np.linalg.norm(np.cross(f[1,:3]-f[0,:3],f[2,:3]-f[0,:3]))>1e-7:fragments.append(f)
    return np.array(fragments)

def pack(buf,ms,changes):
    for m in sorted(ms,key=lambda m:-m['vertex_offset']):
        if m['name'] not in changes:continue
        start=m['vertex_offset']
        stop=start+m['v'].nbytes+4+m['i'].nbytes
        v=np.ndarray(m['v'].shape,dtype='<f4',buffer=buf,offset=start)
        delete,parts=changes[m['name']]
        keep=np.ones(len(m['i']),bool)
        keep[delete]=False
        tris=np.concatenate([v[m['i'][keep]],*parts])
        del v
        verts,idx=np.unique(tris.reshape(-1,11),axis=0,return_inverse=True)
        assert len(verts)<=65535
        data=struct.pack('<I',len(verts))+verts.astype('<f4').tobytes()+struct.pack('<I',idx.size)+idx.astype('<u2').tobytes()
        buf[start-4:stop]=data
    return buf

