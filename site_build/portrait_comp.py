import sys,glob,os,numpy as np
from PIL import Image
from post import post
def run(d,dst):
    L=lambda f:np.asarray(Image.open(f).convert('RGB')).astype(np.float32)/255
    base=L(os.path.join(d,'fig.png'))
    gs=sorted(glob.glob(os.path.join(d,'ghost_*.png')))
    out=base.copy()
    for i,g in enumerate(gs):
        a=0.22+0.45*(i/max(1,len(gs)-1))
        G=L(g); lum=G.max(2,keepdims=True); w=a*np.clip((lum-0.12)/0.5,0,1)
        out=np.maximum(out,G*w)   # lighten: bright skin of earlier poses glows through like a long exposure
    o=np.asarray(Image.open(os.path.join(d,'ovl.png')).convert('RGBA')).astype(np.float32)/255
    al=o[...,3:]*.85; out=out*(1-al)+o[...,:3]*al; out=1-(1-out)*(1-o[...,:3]*o[...,3:]*.35)
    tmp=dst+'.png'; Image.fromarray((np.clip(out,0,1)*255+.5).astype(np.uint8)).save(tmp); post(tmp,dst,q=82); os.remove(tmp)
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
