import sys,subprocess,pathlib,numpy as np
H=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(H.parents[1]/'pipeline'));import config
from PIL import Image
M,outn,*R=sys.argv[1:];b=np.load(H/f'bau_{M}.npz');n=len(b['s']);V=b['V'].reshape(n,-1,3);F=[str(x) for x in sorted((H/('karte' if M=='karte' else 'out/ns_nordschleife')).glob('*.kn5'))]
def c(st,h,v=10):a=V[int(st*2)%n,v].copy();a[1]+=h;return a
def eins(r):
    if ';' in r:a=np.array([float(x) for x in r.split(';')]);p,q=a[:3],a[3:]
    else:p,q=c(float(r),1.4),c(float(r)+35,.9)
    f=H/f'b_{abs(hash(r))}.png';x=subprocess.run([str(config.BLENDER),'-b','--python',str(H.parent/'ost2/render_preview_weit.py'),'--',str(f)]+[f'{x:.2f}' for x in [*p,*q]]+F,capture_output=True,text=True,timeout=1500);assert f.exists(),x.stdout[-500:]+x.stderr[-500:];return f
f=[eins(r) for r in R];im=Image.new('RGB',(1600,450*((len(f)+1)//2)))
for i,x in enumerate(f):im.paste(Image.open(x).convert('RGB').resize((800,450)),(i%2*800,i//2*450));x.unlink()
im.save(H/outn)
