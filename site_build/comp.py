import sys,numpy as np
from PIL import Image
from post import post
def comp(fig,ovl,dst,op=0.85,q=84):
    a=np.asarray(Image.open(fig).convert('RGB')).astype(np.float32)/255
    o=np.asarray(Image.open(ovl).convert('RGBA')).astype(np.float32)/255
    al=o[...,3:]*op
    out=a*(1-al)+o[...,:3]*al
    out=1-(1-out)*(1-o[...,:3]*o[...,3:]*0.35)   # a little extra screen glow
    tmp=dst+'.tmp.png'; Image.fromarray((np.clip(out,0,1)*255+.5).astype(np.uint8)).save(tmp)
    post(tmp,dst,q=q); import os; os.remove(tmp)
if __name__=='__main__': comp(sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]) if len(sys.argv)>4 else .85)
