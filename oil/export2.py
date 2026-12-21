from pathlib import Path
import csv,numpy as np
from scipy.optimize import minimize
files=[]
for prefix in ['fir','deep','delay','lstm11_','casc23_']:
 paths=sorted(Path('.').glob(prefix+'*.npz'),key=lambda p:int(p.stem[len(prefix):]))
 if paths: files.extend(paths[-3:])
v=np.stack([np.load(p)['v'] for p in files],-1).astype(float)
p=np.stack([np.load(f)['p'] for f in files],-1).astype(float)
assert np.isfinite(v).all() and np.isfinite(p).all()
def score(w):
 return np.abs(v[:600]@w[:-1]+w[-1]).mean()
n=len(files)
w=minimize(score,np.r_[np.ones(n)/n,0.],method='SLSQP',bounds=[(0,1)]*n+[(-1,1)],constraints=dict(type='eq',fun=lambda w:w[:-1].sum()-1),tol=1e-9).x
for f,a,b in zip(files,abs(v).mean((0,1)),w): print(f,round(a,6),round(b,4))
r=abs(v[600:]@w[:-1]+w[-1])
old=.2913*np.load('fir34.npz')['v']+.1146*np.load('deep29.npz')['v']+.5941*np.load('deep34.npz')['v']+.001956
delta=abs(old[600:]).mean(1)-r.mean(1)
print('paired gain',delta.mean(),'SE',delta.std()/np.sqrt(len(delta)))
from model import x,mode
switch=(np.diff(mode(x[13100:])[:,71:])!=0).any(1)
for mask in [switch,~switch]:
 print(mask.sum(),abs(old[600:][mask]).mean(),r[mask].mean())
print('bias',w[-1],'MAE',r.mean(),'days',r.reshape(-1,4,24).mean((0,2)))
out=p@w[:-1]+w[-1]
with open('学生包/sample_submission.csv',encoding='utf-8-sig') as f: header,*rows=csv.reader(f)
assert header==['sample_id']+['y_step_'+str(i) for i in range(1,97)]
assert [row[0] for row in rows]==list(map(str,range(3389)))
assert out.shape==(3389,96) and np.isfinite(out).all()
with open('submission_v2.csv','w',encoding='utf8',newline='') as f:
 writer=csv.writer(f)
 writer.writerow(header)
 for row,values in zip(rows,out): writer.writerow([row[0]]+[format(k,'.8f') for k in values])
with open('submission_v2.csv',encoding='utf8') as f: h,*data=csv.reader(f)
assert header==h and [s[0] for s in data]==[s[0] for s in rows]
np.testing.assert_allclose(np.array([s[1:] for s in data],float),out,atol=1e-8)
print('verified',out.size)
