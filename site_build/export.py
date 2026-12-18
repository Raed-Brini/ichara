import numpy as np,json
PICK={'asslema':('asslemax','session_raed_1785353910.txt',5),
      'cava':('cvx','session_raed_1785354529.txt',22),
      'hamdoullah':('al hamdux','session_self_1785354771.txt',4)}
def fill(arr,stat):
    arr=arr.copy(); idx=np.where(stat>0.5)[0]
    if len(idx)==0: return None
    for t in range(30):
        if stat[t]<.5:
            # nearest valid frame
            n=idx[np.argmin(np.abs(idx-t))]; arr[t]=arr[n]
    return arr
def smooth(a,k=1):
    b=a.copy()
    for t in range(30):
        lo,hi=max(0,t-k),min(30,t+k+1); b[t]=a[lo:hi].mean(0)
    return b
out={}
for name,(cls,f,i) in PICK.items():
    l=open(f'../dataset/{cls}/{f}').read().strip().split('\n')[i]
    v=np.array([float(x) for x in l.split(',')]).reshape(30,333)
    st=v[:,:3]
    hands=[]
    for j,(a,b) in enumerate([(3,66),(66,129)]):
        h=fill(v[:,a:b].reshape(30,21,3),st[:,j])
        if h is not None: hands.append({'side':'L' if j==0 else 'R','present':st[:,j].round().tolist(),'xyz':smooth(h).round(4).tolist()})
    pose=v[:,153:168].reshape(30,5,3); face=v[:,129:153].reshape(30,8,3)
    out[name]={'hands':hands,'pose':smooth(pose,2).round(4).tolist(),'face':smooth(face,2).round(4).tolist()}
    for h in hands:
        x=np.array(h['xyz']); print(name,h['side'],sum(h['present']),'x',x[...,0].min().round(2),x[...,0].max().round(2),'y',x[...,1].min().round(2),x[...,1].max().round(2),'z',x[...,2].min().round(2),x[...,2].max().round(2))
    p=np.array(out[name]['pose']);print('  pose0',p[0].round(2).tolist())
json.dump(out,open('signs.json','w'),separators=(',',':'))
