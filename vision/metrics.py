import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.metrics import f1_score,confusion_matrix
D=np.load('.work/data.npz');y=D['y'];z=np.load('.work/predictions.npz')
print('same',np.array_equal(z['test'],pd.read_csv('submission.csv').label))
for k in ['majority','traditional_plain','traditional_weighted','traditional','cnn','fusion_best_single','fusion_uniform','fusion_uniform_text68','decode_argmax','final']:
 p=z[k];print(k,f1_score(y,p,average='macro'),(y==p).mean())
fig,ax=plt.subplots(figsize=(6,3.3))
m=confusion_matrix(y,z['final'])
ax.imshow(m/m.sum(1,keepdims=True),cmap='Blues',aspect='auto')
for (i,j),v in np.ndenumerate(m):
 if v:ax.text(j,i,str(v),ha='center',va='center',color='white' if i==j else '#133451')
ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted label',ylabel='True label')
fig.tight_layout();fig.savefig('cm.png',dpi=300)
for k in ['fusion_uniform_text68','decode_argmax','final']:
 print(k,np.round(f1_score(y,z[k],average=None),4))
fig,axes=plt.subplots(2,5,figsize=(7,3.2))
for j,(a,b) in enumerate([(0,8),(8,0),(4,2),(5,3),(9,1)]):
 for row in [0,1]:
  ax=axes[row,j]
  c=b if row==0 else a
  i=np.flatnonzero((y==a)&(z['final']==c))[0]
  ax.imshow(D['x'][i],interpolation='nearest')
  ax.axis('off');ax.set_title(f'#{i}   {a} → {c}',fontsize=10)
fig.tight_layout();fig.savefig('examples.png',dpi=300)
