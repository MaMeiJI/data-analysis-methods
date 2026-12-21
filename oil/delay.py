from model import *
import torch as t, torch.nn as nn
t.set_num_threads(4)
t.manual_seed(100)
def features(x):
 a,b,c,e,v,h=x.transpose(2,0,1)
 m=mode(x)
 lag=lambda k:a[:,np.maximum(np.arange(168)-k,0)]
 l=np.where(m>0,lag(16),lag(4))
 return t.tensor(np.stack([a,b,c,e,m,h,a*a-1,a*b,b*c,a*m,b*m,c*m,e*m,h*m,v,l,np.tanh(l),np.tanh(a),np.tanh(b),np.tanh(c),lag(4),lag(16),l*b,np.tanh(a)*b,np.tanh(b)*a,np.tanh(b)*c,np.tanh(b)*a*a],2),dtype=t.float32)
X=features(x)
Y=t.tensor((y-35)/7,dtype=t.float32)
T=features(np.load(d/'test_x.npy'))
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  
  self.drive=nn.Sequential(nn.Linear(27,32),nn.SiLU(),nn.Linear(32,12))
  self.direct=nn.Linear(27,12)
  self.gate=nn.Linear(27,12)
  nn.init.zeros_(self.gate.weight)
  self.gate.bias.data.copy_(t.tensor([-3.2,-2.4,-1.3,0,1,2]*2))
  self.out=nn.Sequential(nn.Linear(39,32),nn.SiLU(),nn.Linear(32,1))
 def forward(self,z):
  z=z
  u=self.drive(z)+self.direct(z)
  g=self.gate(z).sigmoid()*.20
  p=(-g).log1p().cumsum(1).exp()
  s=p*(u*g/p).cumsum(1)
  return self.out(t.cat([s[:,72:],z[:,72:]],2)).squeeze(-1)
net=Net()
opt=t.optim.AdamW(net.parameters(),lr=.008)
def pred(z):
 with t.no_grad():return t.cat([net(q) for q in z.split(256)])
for epoch in range(35):
 for group in opt.param_groups:group['lr']=.004 if epoch<16 else .002 if epoch<27 else .0004
 for i in t.randperm(12500).split(128):
  r=net(X[i])-Y[i]
  loss=r.square().mean()+3*(r[:,1:]-.86*r[:,:-1]).square().mean()
  opt.zero_grad();loss.backward();opt.step()
 r=(pred(X[12500:])-Y[12500:])*7
 print(epoch,r.abs().mean().item(),r.std().item(),r.abs().mean(0)[::24].tolist(),flush=True)
 if epoch%5==4 or epoch==0:
  np.savez('delay%d'%epoch,v=r.numpy(),p=pred(T).numpy()*7+35)
  t.save(net.state_dict(),'delay.pt')
