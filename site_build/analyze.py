import numpy as np,glob,os,json
R={}
for cls in ['asslemax','cvx','al hamdux']:
    best=[]
    for f in glob.glob(f'../dataset/{cls}/*.txt'):
        for i,l in enumerate(open(f)):
            v=np.array([float(x) for x in l.strip().split(',')]).reshape(30,333)
            st=v[:,:3]; L=v[:,3:66].reshape(30,21,3); Rh=v[:,66:129].reshape(30,21,3)
            face=v[:,129:153].reshape(30,8,3); pose=v[:,153:168].reshape(30,5,3)
            lr,rr=st[:,0].mean(),st[:,1].mean()
            mot=np.abs(np.diff(Rh,axis=0)).sum()+np.abs(np.diff(L,axis=0)).sum()
            best.append((lr+rr, mot, os.path.basename(f), i, lr, rr))
    best.sort(key=lambda b:(-b[0],-b[1]))
    print(cls,len(best)); [print('  ',b) for b in best[:4]]
