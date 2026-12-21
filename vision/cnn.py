import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, pandas as pd, cv2, torch, time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn import functional as F
P=Path('student_package')
tr=pd.read_csv(P/'train.csv'); te=pd.read_csv(P/'sample_submission.csv')
y=tr.label.to_numpy()
def read(df,folder):
 return np.stack([cv2.imread(str(P/folder/(i+'.png')))[:,:,::-1] for i in df.image_id])
x=np.concatenate([read(tr,'train'),read(te,'test')])
folds=list(StratifiedKFold(5,shuffle=True,random_state=2026).split(y,y))
np.savez('.work/data.npz',x=x,y=y)
torch.set_num_threads(3)
X=torch.tensor(x).permute(0,3,1,2).float().div(127.5).sub(1).contiguous(memory_format=torch.channels_last)
Y=torch.tensor(y)
def block(i,o):
 return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.SiLU())
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.layers=nn.Sequential(block(3,24),block(24,24),nn.MaxPool2d(2),block(24,48),block(48,48),nn.MaxPool2d(2),block(48,72),block(72,72),nn.MaxPool2d(2),block(72,96))
  self.fc=nn.Linear(96*4,10)
 def forward(self,z):
  z=self.layers(z)
  return self.fc(F.avg_pool2d(z,2).flatten(1))
def aug(z,g):
 b=len(z); a=torch.zeros(b,2,3)
 a[:,0,0]=(0.88+torch.rand(b,generator=g)*.24)*torch.where(torch.rand(b,generator=g)<.5,-1,1)
 a[:,1,1]=.88+torch.rand(b,generator=g)*.24
 a[:,0,1]=torch.rand(b,generator=g)*.24-.12
 a[:,1,0]=-a[:,0,1]
 a[:,:,2]=torch.rand(b,2,generator=g)*.4-.2
 z=F.grid_sample(z,F.affine_grid(a,z.shape,align_corners=False),padding_mode='reflection',align_corners=False)
 return (z*(.8+.4*torch.rand(b,3,1,1,generator=g))+.17*(torch.rand(b,3,1,1,generator=g)-.5)).contiguous(memory_format=torch.channels_last)
def run(t,v,seed,epochs):
 torch.manual_seed(seed); g=torch.Generator().manual_seed(seed); rng=np.random.default_rng(seed)
 m=Net().to(memory_format=torch.channels_last)
 opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.018)
 counts=np.bincount(y[t],minlength=10)
 sampler=torch.tensor(counts[y[t]]**(-.45))
 prior=torch.tensor(np.log(counts/counts.sum()),dtype=torch.float32)
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
 out=[]
 for ep in range(epochs):
  m.train()
  for ix in torch.multinomial(sampler,384,replacement=True,generator=g).split(48):
   ind=t[ix.numpy()]; zz=aug(X[ind],g); yy=Y[ind]
   a=float(rng.beta(.38,.38)) if rng.random()<.55 else 1.
   pred=m(a*zz+(1-a)*zz.flip(0))+.45*prior
   loss=a*F.cross_entropy(pred,yy,label_smoothing=.02)+(1-a)*F.cross_entropy(pred,yy.flip(0),label_smoothing=.02)
   opt.zero_grad(); loss.backward(); opt.step()
  sch.step()
  if ep+1 in (epochs//2, epochs*3//4, epochs):
   m.eval()
   with torch.no_grad():
    pv=torch.cat([(m(zz)+m(zz.flip(3)))/2 for zz in X[v].split(64)])
   out.append(pv.numpy())
 return np.stack(out)
if __name__=='__main__':
 from sklearn.metrics import f1_score
 for i,(t,v) in enumerate(folds):
  p=run(t,v,100+i,36)
  np.savez(f'.work/cnn{i}.npz',v=v,p=p)
  print(i,[round(f1_score(y[v],q.argmax(1),average='macro'),3) for q in p],flush=True)
 p=np.mean([run(np.arange(len(y)),np.arange(len(y),len(x)),seed,40) for seed in (101,201,301)],axis=0)
 np.save('.work/cnn_test.npy',p)
