from eval import *
from collections import Counter
from PIL import Image
from repeat import load, fitheads, S2
from hashlib import sha256
from pathlib import Path
import csv
T=Path('student_package')
a=pd.read_csv(T/'train.csv'); b=pd.read_csv(T/'sample_submission.csv')
assert len(a)==len(b)==378
assert a.image_id.is_unique and b.image_id.is_unique
assert set(a.image_id)=={p.stem for p in (T/'train').glob('*.png')}
assert set(b.image_id)=={p.stem for p in (T/'test').glob('*.png')}
for folder,d in (('train',a),('test',b)):
 for i in d.image_id:
  with Image.open(T/folder/(i+'.png')) as im: assert (im.mode,im.size)==('RGB',(32,32))
R=json.load(open('.work/results.json',encoding='utf-8'))
yp=np.load('.work/predictions.npz')['final']
submit=pd.read_csv('submission.csv')
assert submit.columns.tolist()==['image_id','label'] and submit.image_id.equals(b.image_id)
assert pd.api.types.is_integer_dtype(submit.label) and submit.label.between(0,9).all()
assert (np.bincount(submit.label,minlength=10)==R['test_counts']).all()
assert np.all(submit.label.to_numpy()==np.load('.work/predictions.npz')['test'])
assert np.all(confusion_matrix(y,yp)==R['models']['final']['cm'])
assert np.isclose(f1_score(y,yp,average='macro'),R['models']['final']['f1'])
rng=np.random.default_rng(2026)
ids=[np.flatnonzero(y==c) for c in range(10)]
base=np.load('.work/predictions.npz')['traditional_plain']
paired=[]
draws=[]
for _ in range(2000):
 ix=np.concatenate([rng.choice(q,len(q)) for q in ids])
 C=np.bincount(y[ix]*10+yp[ix],minlength=100).reshape(10,10)
 draws.append(np.mean(2*C.diagonal()/(C.sum(0)+C.sum(1))))
 C0=np.bincount(y[ix]*10+base[ix],minlength=100).reshape(10,10)
 paired.append(draws[-1]-np.mean(2*C0.diagonal()/(C0.sum(0)+C0.sum(1))))
cv=np.quantile(draws,[.025,.975]).tolist()
rank=Counter((int(a),int(b)) for a,b in zip(y,yp) if a!=b).most_common()
errors=[]
def add(a,b,w=1):
 for i in np.flatnonzero((y==a)&(yp==b)):
  v=[int(i),a,b]
  if v not in errors:
   errors.append(v)
   w-=1
   if w<=0: break
for a0,b0 in [pair for pair,_ in rank[:4]]: add(a0,b0,1)
for (a0,b0),_ in rank:
 if a0 in (3,5,6,7) and len(errors)<8: add(a0,b0)
for (a0,b0),_ in rank:
 if len(errors)<8: add(a0,b0)
data=dict(id_overlap=len(set(a.image_id)&set(b.image_id)),pixel_overlap=len({z.tobytes() for z in x[:n]}&{z.tobytes() for z in x[n:]}),bootstrap=cv,paired_delta=np.quantile(paired,[.025,.975]).tolist(),errors=errors,fold_counts=[np.bincount(y[v],minlength=10).tolist() for t,v in S],sha256=sha256(Path('submission.csv').read_bytes()).hexdigest())
if Path('.work/repeat.json').exists():
 data['repeat']=R['graph']['repeat'] if 'graph' in R else json.load(open('.work/repeat.json'))[0]['repeat']
json.dump(data,open('.work/audit.json','w'),indent=2)
print(data)
