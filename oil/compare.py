from model import *
import matplotlib.pyplot as plt
i=13100
truth=y[i:]
M=mode(x)
switch=(np.diff(M[i:,71:])!=0).any(1)
print('switch',switch.sum())
def show(name,r):
 a=abs(r)
 print(name,np.round([a.mean(),*a.reshape(-1,4,24).mean((0,2)),a[switch].mean(),a[~switch].mean()],6))
 return a.mean(1)
show('median',truth-np.median(y[:12500],axis=0))
for k in range(3):
 def make(s):
  a=x[s].copy()
  if k:a[:,:,4]=M[s]
  f=[a[:,72:]]
  if k==2:
   for alpha in [.05,.2]:
    z=a.copy()
    for j in range(1,168):z[:,j]=alpha*z[:,j]+(1-alpha)*z[:,j-1]
    f.append(z[:,72:])
  return np.concatenate(f+[np.ones_like(f[0][:,:,:1])],2).reshape(-1,7+12*(k==2))
 X=make(slice(12500));w=np.linalg.solve(X.T@X,X.T@y[:12500].ravel())
 show(k,(make(slice(i,None))@w).reshape(truth.shape)-truth)
exec(open('export2.py',encoding='utf-8-sig').read().split('with open')[0])
r=v[600:]@w[:-1]+w[-1]
for j in [2,5,8,11,13]:show(j,v[600:,:,j])
show('old',old[600:]);show('mix',r)
fig,ax=plt.subplots(figsize=(7,2.7))
for a,b in [(old[600:],'V3'),(r,'V4')]:
 for mask,c in [(switch,'switch'),(~switch,'stable')]:
  ax.plot(range(1,97),abs(a[mask]).mean(0),label=b+' '+c,lw=1.3)
ax.legend(ncol=2,frameon=False,fontsize=8);ax.set(xlabel='Forecast hour',ylabel='MAE');ax.grid(alpha=.2)
fig.tight_layout();fig.savefig('oil.png',dpi=300)

