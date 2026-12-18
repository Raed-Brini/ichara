# bloom + vignette, writes jpg/webp
import sys,numpy as np
from PIL import Image,ImageFilter
def post(src,dst,q=86,glow=1.0):
    im=np.asarray(Image.open(src).convert('RGB')).astype(np.float32)/255
    lum=im.max(2,keepdims=True)
    br=np.clip(im*(np.clip(lum-0.42,0,1)/np.maximum(lum,1e-4)),0,1)
    b8=Image.fromarray((br*255).astype(np.uint8)); h,w=im.shape[:2]; s=w/1200
    acc=np.zeros_like(im)
    for r,wt in ((4,.55),(14,.45),(40,.35),(110,.25)):
        acc+=np.asarray(b8.filter(ImageFilter.GaussianBlur(r*s))).astype(np.float32)/255*wt
    out=1-(1-im)*(1-np.clip(acc*glow,0,1))
    yy,xx=np.mgrid[0:h,0:w]; d=np.sqrt(((xx-w/2)/(w/2))**2+((yy-h/2)/(h/2))**2)
    out*=(1-0.35*np.clip(d-0.55,0,1)**1.6)[...,None]
    o=Image.fromarray((np.clip(out,0,1)*255+0.5).astype(np.uint8))
    if dst.endswith('.webp'): o.save(dst,quality=q,method=6)
    else: o.save(dst,quality=q,optimize=True,progressive=True)
if __name__=='__main__': post(sys.argv[1],sys.argv[2])
