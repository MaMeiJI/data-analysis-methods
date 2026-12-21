import numpy as np
from pathlib import Path
d=Path('学生包')
x=np.load(d/'train_x.npy').astype(float)
y=np.load(d/'train_y.npy').astype(float)
def mode(x):
 m=x[:,:,4]
 return np.take_along_axis(m,np.maximum.accumulate(np.where(m!=0,np.arange(168),0),1),1)
if __name__=='__main__':
 a=x[:,73:].reshape(-1,6)
 b=y[:,1:].ravel()
 p=y[:,:-1].ravel()
 m=mode(x)[:,73:].ravel()
 f=np.c_[p-35,m,a,a**2,a*m[:,None],np.ones(len(p))]
 w=np.linalg.lstsq(f,b-35,rcond=None)[0]
 r=b-35-f@w
 print(w,r.std(),np.percentile(r,[0,1,50,99,100]),np.corrcoef(r.reshape(-1,95)[:,:-1].ravel(),r.reshape(-1,95)[:,1:].ravel()))
 print(y.mean(),np.unique(x[:,:,4],return_counts=True))
