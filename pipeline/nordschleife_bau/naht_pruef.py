import sys;sys.argv=['pruef.py','karte']
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('pruef.py',encoding='utf-8').read())
P3=VB.P
def mesh(i,o):
    p=P3[i]+np.asarray(o)[:,None]*VB.nv[i];return hoehen(np.c_[p[:,0]-476000,5469000-p[:,1]])
print('Station  Achse-Soll  Netz bei -1.5  Differenz   Spiel gemessen (dy)')
sp={3200:-.05,3270:-.79,3315:-.65,3050:-.05}
for i in (3050,3200,3230,3250,3270,3290,3300,3315,3330): print(i,round(VB.Z[i]-100,2),mesh(i,[-1.5]).round(2),(mesh(i,[-1.5])-(VB.Z[i]-100)).round(2),sp.get(i))
print('Längsprofil auf der Fahrspur, Sprung je m und Knick:')
q=np.arange(3180,3334)
for o in (-3,-1.5,0,1.5,3):
    h=np.array([mesh(i,[o])[0] for i in q]);print(o,'größter Schritt/m',np.nanmax(abs(np.diff(h))).round(3),'größter Knick',np.nanmax(abs(np.diff(h,2))).round(3),'bei',q[np.nanargmax(abs(np.diff(h,2)))+1],'NaN',np.isnan(h).sum())
# quer über die Naht auf die Runde
for i in (3270,3290,3310,3330):
    o=np.arange(-9,9.1,.25);h=mesh(i,o);d=np.diff(h);k=np.nanargmax(abs(d));print('quer',i,'größte Stufe je 25 cm',round(float(d[k]),3),'bei Versatz',o[k],'| Höhen',h[::8].round(2))
