"""Turn a transparent render into a one-ink dictionary plate: engraved line screen + contour, on alpha.
Screen is fixed to the page, so the engraving holds still while the figure moves through it."""
import sys, numpy as np
from PIL import Image, ImageFilter
INK=np.array([27,31,20],np.float32); BODY=np.array([250,250,243],np.float32)
def blur(a,r): return np.asarray(Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)),np.float32)/255
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def plate(src, period=6.2, crop=None, depth=None):
    im=Image.open(src).convert('RGBA'); im=im.crop(crop) if crop else im
    a=np.asarray(im,np.float32)/255; al=a[...,3]; g=a[...,:3]@np.array([.3,.59,.11],np.float32)
    H,W=g.shape; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); k=W/800
    loc=g-blur(g*(al>0.5),14*k); t=np.clip((g-.06)/.72,0,1)**.8+loc*.55; t=np.clip(t,0,1)     # tone, with local contrast for fingers and face
    p=period*k; ph=(yy+ (g*9*k) + np.sin(xx/(70*k))*3*k)/p                                  # lines bend with the form
    tri=np.abs((ph%1)-.5)*2; aa=1.4/p
    line=ss(-aa,aa,(1-t)*1.04-tri*1.0-.02)
    ph2=(xx*.5+yy*.86)/p; tri2=np.abs((ph2%1)-.5)*2; cross=ss(-aa,aa,(.34-t)*1.9-tri2)            # cross-hatching only in the darks
    s=blur(g,1.1*k); gx=np.gradient(s,axis=1); gy=np.gradient(s,axis=0); e=ss(.034/k,.075/k,np.hypot(gx,gy))*(al>.6)
    sa=blur(al,1.0*k); rim=ss(.10,.55,np.hypot(np.gradient(sa,axis=1),np.gradient(sa,axis=0))*3.2*k)
    ink=np.clip(np.maximum.reduce([line,cross,e*.9]),0,1)*al
    if depth:                                          # outline overlaps: the nearer shape gets a paper halo and an ink contour
        dim=Image.open(depth).convert('RGB'); dim=dim.crop(crop) if crop else dim
        z=np.asarray(dim,np.float32)[...,0]/255; z=np.where(al>.5,z,1)
        r=max(1,int(round(1.7*k))); zi=Image.fromarray((z*255).astype(np.uint8))
        near=np.asarray(zi.filter(ImageFilter.MinFilter(2*r+1)),np.float32)/255; near2=np.asarray(zi.filter(ImageFilter.MinFilter(2*(3*r)+1)),np.float32)/255
        con=blur(((z-near)>.062).astype(np.float32),.6*k); halo=blur(((z-near2)>.062).astype(np.float32),.6*k)
        ink=ink*(1-np.clip(halo*1.2,0,1)*al); ink=np.maximum(ink,ss(.25,.6,con)*al)
    ink=np.maximum(ink,rim)
    A=np.maximum(al,rim); rgb=BODY*(1-ink[...,None])+INK*ink[...,None]
    return Image.fromarray(np.dstack([rgb,A*255]).clip(0,255).astype(np.uint8),'RGBA')
if __name__=='__main__': plate(sys.argv[1]).save(sys.argv[2])
