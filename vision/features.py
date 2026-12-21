import os,sys
os.environ['OMP_NUM_THREADS']='3'
os.environ['OPENBLAS_NUM_THREADS']='2'
import torch, numpy as np
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(4)
def conv(a,b,k,s=1,p=0):
 return nn.Conv2d(a,b,k,s,p,bias=False)
class Block(nn.Module):
 def __init__(self,a,b,s):
  super().__init__()
  self.conv1=conv(a,b,3,s,1); self.bn1=nn.BatchNorm2d(b)
  self.conv2=conv(b,b,3,1,1); self.bn2=nn.BatchNorm2d(b)
  self.downsample=nn.Sequential(conv(a,b,1,s),nn.BatchNorm2d(b)) if s!=1 else nn.Identity()
 def forward(self,x):
  return (self.bn2(self.conv2(self.bn1(self.conv1(x)).relu()))+self.downsample(x)).relu()
class Res(nn.Module):
 def __init__(self):
  super().__init__()
  self.conv1=conv(3,64,7,2,3); self.bn1=nn.BatchNorm2d(64)
  for i,(a,b) in enumerate(zip((64,64,128,256),(64,128,256,512)),1):
   setattr(self,f'layer{i}',nn.Sequential(Block(a,b,1 if i==1 else 2),Block(b,b,1)))
  self.fc=nn.Linear(512,1000)
 def forward(self,x):
  x=F.max_pool2d(self.bn1(self.conv1(x)).relu(),3,2,1)
  x=self.layer2(self.layer1(x))
  return self.layer3(x)
def setup(kind):
 if kind=='resnet18':
  m=Res(); m.load_state_dict(torch.load('.work/resnet18.pth',map_location='cpu'))
  def run(x):
   x=m(x); z=m.layer4(x)
   return (F.adaptive_avg_pool2d(x,2).flatten(1),z.mean((2,3)),z.amax((2,3)))
 elif kind=='convnext':
  sys.path.insert(0,'.work/vendor')
  from torchvision.models import convnext_tiny
  m=convnext_tiny(); m.load_state_dict(torch.load('.work/convnext.pth',map_location='cpu'))
  def run(x):
   x=m.features[:6](x); z=m.features[6:](x)
   return (F.adaptive_avg_pool2d(x,2).flatten(1),m.classifier[0](z.mean((2,3),keepdim=True)).flatten(1),z.amax((2,3)))
 elif kind in ('dino','dinobase','dinoreg'):
  from transformers import Dinov2Config,Dinov2Model
  h=768 if kind=='dinobase' else 384
  args=dict(hidden_size=h,num_attention_heads=h//64,image_size=518,patch_size=14)
  if kind=='dinoreg':
   from transformers import Dinov2WithRegistersConfig,Dinov2WithRegistersModel
   m=Dinov2WithRegistersModel(Dinov2WithRegistersConfig(**args,num_register_tokens=4))
  else: m=Dinov2Model(Dinov2Config(**args))
  if Path(f'.work/{kind}.pth').exists():
   sd=torch.load(f'.work/{kind}.pth',map_location='cpu')
   d={}
   for k,v in sd.items():
    parts=k.split('.')
    if k=='register_tokens': d['embeddings.register_tokens']=v
    elif k in ('cls_token','mask_token','pos_embed'):
     d['embeddings.'+{'cls_token':'cls_token','mask_token':'mask_token','pos_embed':'position_embeddings'}[k]]=v.reshape(1,h) if k=='mask_token' else v
    elif k.startswith('patch_embed.proj.'): d[k.replace('patch_embed.proj','embeddings.patch_embeddings.projection')]=v
    elif k.startswith('norm.'): d['layer'+k]=v
    elif k.startswith('blocks.'):
     base='encoder.layer.'+parts[1]+'.'
     name='.'.join(parts[2:-1]); end=parts[-1]
     if name=='attn.qkv':
      for a,w in zip(('query','key','value'),v.chunk(3)): d[base+'attention.attention.'+a+'.'+end]=w
     else:
      name={'attn.proj':'attention.output.dense','norm1':'norm1','norm2':'norm2','mlp.fc1':'mlp.fc1','mlp.fc2':'mlp.fc2','ls1':'layer_scale1','ls2':'layer_scale2'}[name]
      d[base+name+'.'+('lambda1' if end=='gamma' else end)]=v
   m.load_state_dict(d)
  else:
   from safetensors.torch import load_file
   m.load_state_dict(load_file('.work/dino.safetensors'),strict=False)
  def run(x):
   z=m(x).last_hidden_state
   return (z[:,0],z[:,5 if kind=='dinoreg' else 1:].mean(1))
 m.eval()
 if kind not in ('dino','dinobase','dinoreg'): m.to(memory_format=torch.channels_last)
 return run
if __name__=='__main__':
 kind=sys.argv[1]
 run=setup(kind)
 x=np.load('.work/data.npz')['x']
 mean=torch.tensor([.485,.456,.406])[None,:,None,None]
 std=torch.tensor([.229,.224,.225])[None,:,None,None]
 with torch.inference_mode():
  for s in map(int,sys.argv[2:]):
   all_views=[]
   for view in range(2):
    batches=[]
    for part in np.array_split(x,(len(x)+23)//24):
     a=torch.tensor(part.copy()).permute(0,3,1,2).float()/255.
     a=F.interpolate(a,(s,s),mode='bicubic',align_corners=False).clamp(0,1)
     a=(a-mean)/std
     if view: a=a.flip(3)
     batches.append([f.numpy() for f in run(a.contiguous(memory_format=torch.channels_last))])
    all_views.append([np.concatenate(a) for a in zip(*batches)])
   np.savez(f'.work/{kind}_{s}.npz',**{f'group{i}':np.stack(pair,axis=1) for i,pair in enumerate(zip(*all_views))})
   print(kind,s,'done',flush=True)


