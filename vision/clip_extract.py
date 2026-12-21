import os, sys
os.environ['OMP_NUM_THREADS']='4'
sys.path[:0]=['.work/vendor','.work/CLIP-main']
import numpy as np, torch, clip
from PIL import Image
from torch.nn.functional import normalize
torch.set_num_threads(5)
name=sys.argv[1] if len(sys.argv)>1 else 'clip'
m, preprocess=clip.load(f'.work/{name}.pt',device='cpu',jit=False)
data=np.load('.work/data.npz')['x']
names=[
 ['airplane','aeroplane','aircraft'],
 ['automobile','car','passenger car'],
 ['bird','wild bird'],
 ['cat','domestic cat','kitten'],
 ['deer','wild deer'],
 ['dog','domestic dog','puppy'],
 ['frog','small frog'],
 ['horse','domestic horse'],
 ['ship','large boat','vessel'],
 ['truck','cargo truck','lorry']]
templates=[
 'a photo of a {}.','a low resolution photo of a {}.','a blurry photo of a {}.',
 'a pixelated photo of a {}.','a small photo of a {}.','a cropped photo of a {}.',
 'a photo of the {}.','a photo with a {} in it.','a close-up photo of a {}.',
 'a photo of a small {}.','a photo of a large {}.','a photo of one {}.']
with torch.inference_mode():
 text=[]
 for synonyms in names:
  tokens=clip.tokenize([t.format(s) for s in synonyms for t in templates])
  text.append(normalize(m.encode_text(tokens).float(),dim=-1).mean(0))
 text=normalize(torch.stack(text),dim=-1)
 outs=[]
 for view in range(2):
  r=[]
  for ids in np.array_split(np.arange(len(data)),(len(data)+23)//24):
   a=torch.stack([preprocess(Image.fromarray(data[i] if view==0 else data[i,:,::-1].copy())) for i in ids])
   r.append(normalize(m.encode_image(a).float(),dim=1))
  outs.append(torch.cat(r))
  print('CLIP view',view,'done',flush=True)
 features=torch.stack(outs,dim=1)
 scores=(features@text.T).mean(1)
 np.savez(f'.work/{name}_224.npz',group0=features.numpy())
 np.save(f'.work/{name}_text.npy',scores.numpy())
