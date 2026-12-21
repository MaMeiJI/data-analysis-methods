"""Post-hoc paired comparisons of saved out-of-fold predictions."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
y=np.load('.work/data.npz')['y']
Z=np.load('.work/predictions.npz')
counts=np.bincount(y)
groups=[counts>=50,(counts>=20)&(counts<50),counts<20]
rng=np.random.default_rng(2026)
ix=np.concatenate([rng.choice(np.where(y==c)[0],(2000,n)) for c,n in enumerate(counts)],axis=1)
def boot(p):
    c=np.array([np.bincount(v,minlength=100).reshape(10,10) for v in (y*10+p)[ix]])
    return (2*c.diagonal(axis1=1,axis2=2)/(c.sum(1)+c.sum(2))).mean(1)
fig,ax=plt.subplots(figsize=(7,2.8))
for j,key in enumerate(['fusion_uniform','fusion_uniform_text68','final']):
    p=Z[key]; f=f1_score(y,p,average=None)
    print(key)
    for g in groups:
        m=g[y]
        print(m.sum(),(p[m]==y[m]).sum(),f[g].mean())
    ax.bar(np.arange(10)+(j-1)*.25,f*100,.24,label=['Visual','Visual + text','Calibrated'][j],color=['#93acc1','#156383','#d99041'][j])
    if j:
        print('corrected/lost',((p==y)&(prev!=y)).sum(),((p!=y)&(prev==y)).sum(),np.quantile(boot(p)-boot(prev),[.025,.975]))
    prev=p
ax.set(xticks=np.arange(10),xlabel='Class ID',ylabel='Class F1 (%)',ylim=(0,101))
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.2),ncol=3,frameon=False)
fig.tight_layout();fig.savefig('classes.png',dpi=300)

