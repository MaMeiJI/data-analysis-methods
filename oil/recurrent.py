exec(open('delay.py').read().split('class Net')[0])
import sys
seed=int(sys.argv[1])
t.manual_seed(seed)
name='lstm'+str(seed)+'_'
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.rnn=nn.LSTM(27,32,batch_first=True)
  self.rnn.bias_ih_l0.data[32:64]=t.linspace(0,4.8,32)
  self.out=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
 def forward(self,z):
  return self.out(self.rnn(z)[0][:,72:]).squeeze(-1)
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
