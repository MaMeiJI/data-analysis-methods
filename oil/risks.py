"""Sample-level diagnostics with frozen model checkpoints, no submission edits."""
from model import y
from pathlib import Path
import matplotlib.pyplot as plt
exec(Path('export2.py').read_text(encoding='utf-8-sig').split('with open')[0])
errors=v[600:]@w[:-1]+w[-1]
A=abs(old[600:]).mean(1); B=abs(errors).mean(1)
for label,e in [('old',old[600:]),('uniform',v[600:].mean(2)),('cascade',v[600:,:,13]),('new',errors)]:
    losses=abs(e).mean(1)
    print(label,losses.mean(),np.quantile(losses,[.5,.9,.95,1]),e.mean(),np.sqrt(np.mean(e**2)))
print('wins',sum(B<A),sum(B<abs(v[600:,:,13]).mean(1)),np.quantile(A-B,[0,.1,.5,.9,1]))
M=mode(x[13100:])[:,71:]
change=(np.diff(M)!=0)
for mask in [~switch&(M[:,0]<0),~switch&(M[:,0]>0),change.sum(1)==1,change.sum(1)>=2]:
    if mask.any():print('group',mask.sum(),A[mask].mean(),B[mask].mean(),sum(B[mask]<A[mask]))
fig,axes=plt.subplots(2,1,figsize=(7,4),sharex=True)
for ax,i in zip(axes,[np.argsort(B)[len(B)//2],B.argmax()]):
    a=y[13100+i]
    print('case',i,A[i],B[i],np.flatnonzero(change[i])+1,errors[i].mean())
    for z,name,color in [(a,'Target','#182839'),(a+old[600+i],'V3','#d88a3f'),(a+errors[i],'V4','#107c8b')]:
        ax.plot(range(1,97),z,label=name,color=color,lw=1.4)
    ax.set_ylabel('Oil temperature')
    ax.grid(alpha=.2)
axes[0].legend(ncol=3,fontsize=8,frameon=False)
axes[1].set_xlabel('Forecast hour')
fig.tight_layout();fig.savefig('cases.png',dpi=300)

