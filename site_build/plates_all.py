import os, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
from plate import plate
SG=['asslema','cava','hamdoullah']; OUT='../docs/media'
def bbox(s):
    m=np.zeros((1350,1200),bool)
    for i in range(30): m|=np.asarray(Image.open(f'final/cut_{s}/{i:02d}.png').getchannel('A'))>8
    y,x=np.where(m); return [max(0,x.min()-14),max(0,y.min()-14),min(1200,x.max()+14),1350]
def one(a):
    s,i,b=a; im=plate(f'final/cut_{s}/{i:02d}.png',depth=f'final/cut_{s}/d{i:02d}.png').crop(b)
    if s!='asslema': im=im.resize((int(im.width*.82),int(im.height*.82)),Image.LANCZOS)
    v=np.asarray(im).astype(float); t=np.round(np.clip((v[...,0]-27)/223,0,1)*4)/4; A=np.round(v[...,3]/255*4)/4   # five flat tones, like print
    r=np.dstack([27+t*223,31+t*219,20+t*223,A*255]).round().astype(np.uint8); r[A==0]=0
    Image.fromarray(r,'RGBA').save(f'{OUT}/{s}/{i:02d}.webp',lossless=True,quality=70,method=4)
if __name__=='__main__':
    J={}; T=[]
    for s in SG:
        os.makedirs(f'{OUT}/{s}',exist_ok=True); b=[int(v) for v in bbox(s)]; w,h=b[2]-b[0],b[3]-b[1]; print(s,b)
        js=json.load(open(f'final/cut_{s}/joints.json')); sd=list(js[0])[0]
        J[s]={'w':w,'h':h,'f':[[[round((p[0]*1200-b[0])/w,4),round((p[1]*1350-b[1])/h,4)] for p in fr[sd]] for fr in js]}
        T+=[(s,i,b) for i in range(30)]
    open('../docs/joints.js','w').write('window.JOINTS='+json.dumps(J,separators=(',',':'))+';\n')
    with ProcessPoolExecutor(8) as ex: list(ex.map(one,T))
