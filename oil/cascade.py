exec(open('delay.py').read().split('class Net')[0])
import sys
seed=int(sys.argv[1])
t.manual_seed(seed)
name='casc'+str(seed)+'_'
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.slow=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,4))
  self.rate=nn.Parameter(t.tensor([.8,1.2,1.5,3.]))
  self.drive=nn.Sequential(nn.Linear(31,32),nn.SiLU(),nn.Linear(32,8))
  self.gate=nn.Linear(31,8)
  nn.init.zeros_(self.gate.weight)
  self.out=nn.Sequential(nn.Linear(12,16),nn.SiLU(),nn.Linear(16,1))
 def forward(self,z):
  q=(-self.rate.clamp(.1,10)*.01*t.arange(168)[:,None]).exp()
  s=q*(self.slow(z[:,:,[0,5]])*.05/q).cumsum(1)
  z=t.cat([z,s],2)
  u=self.drive(z)
  g=.32*self.gate(z).sigmoid()
  p=(-g).log1p().cumsum(1).exp()
  f=p*(u*.2/p).cumsum(1)
  return self.out(t.cat([f[:,72:],s[:,72:]],2)).squeeze(-1)
net=Net()
opt=t.optim.AdamW(net.parameters(),lr=.008)
def pred(z):
 with t.no_grad():return t.cat([net(q) for q in z.split(256)])
for epoch in range(55):
 for group in opt.param_groups:group['lr']=.006 if epoch<18 else .002 if epoch<34 else .0006 if epoch<47 else .00015
 for i in t.randperm(12500).split(128):
  r=net(X[i])-Y[i]
  loss=r.square().mean()+5*(r[:,1:]-.84*r[:,:-1]).square().mean()
  opt.zero_grad();loss.backward();opt.step()
 r=(pred(X[12500:])-Y[12500:])*7
 print(epoch,r.abs().mean().item(),r.std().item(),flush=True)
 if epoch%5==4:
  np.savez(name+str(epoch),v=r.numpy(),p=pred(T).numpy()*7+35)
  t.save(net.state_dict(),name+'net.pt')
