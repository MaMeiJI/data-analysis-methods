import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
from pathlib import Path
import cv2, json, itertools, pandas as pd, numpy as np
from scipy import linalg
from scipy.special import softmax
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, precision_recall_fscore_support, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
D=np.load('.work/data.npz'); y=D['y']; x=D['x']; n=len(y); k=10
S=list(StratifiedKFold(5,shuffle=True,random_state=2026).split(y,y)); vtest=np.arange(n,len(x)); qall=np.arange(n)
def unit(a): return a/np.maximum(1e-8,np.linalg.norm(a,axis=-1,keepdims=True))
def grams(a):
 z=unit(a.reshape(-1,a.shape[-1]).astype('float32'))
 g=(z@z.T).reshape(len(a),2,len(a),2)
 return (g.mean((1,3)),np.exp(-2.5*np.maximum(0,1-g)).mean((1,3)))
def traditional():
 hog1=cv2.HOGDescriptor((32,32),(16,16),(8,8),(8,8),9)
 hog2=cv2.HOGDescriptor((32,32),(8,8),(4,4),(4,4),9)
 def describe(a):
  gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY); hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV); lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB)
  hist=[]
  for i,j,h in ((0,0,32),(0,0,16),(0,16,16),(16,0,16),(16,16,16)):
   sn=hsv[i:i+h,j:j+h]; ln=lab[i:i+h,j:j+h]
   hist.extend(np.sqrt(cv2.calcHist([sn],[0,1],None,[12,4],[0,180,0,256]).flatten()/h**2))
   hist.extend(np.sqrt(cv2.calcHist([ln],[1,2],None,[8,8],[0,256,0,256]).flatten()/h**2))
  pix=cv2.resize(lab,(8,8),interpolation=cv2.INTER_AREA).astype(np.float32)-np.array([128,128,128])
  return hog1.compute(gray).ravel(),hog2.compute(gray).ravel(),hist,pix.ravel()
 groups=[[] for _ in range(4)]
 for a in x:
  for j,g in enumerate(zip(describe(a),describe(a[:,::-1].copy()))): groups[j].append(g)
 gg=[grams(np.array(g)) for g in groups]
 return tuple(sum(w*g[i] for w,g in zip((.30,.24,.27,.19),gg)) for i in range(2))
def deep(name, stems=None):
 scales=[]
 for path in ([Path('.work')/(stem+'.npz') for stem in stems] if stems is not None else sorted(Path('.work').glob(name+'_*.npz'))):
  z=np.load(path)
  gg=[grams(z[key]) for key in z.files]
  weights=(.65,.35) if name.startswith('dino') else ((1.0,) if name.startswith('clip') else (.16,.68,.16))
  scales.append(tuple(sum(w*g[j] for w,g in zip(weights,gg)) for j in range(2)))
 return tuple(np.mean([a[j] for a in scales],axis=0) for j in range(2)) if scales else None
def scores(K,t,v,method,power,reg):
 true=y[t]; cnt=np.bincount(true,minlength=k); Y=np.eye(k)[true]
 A=K[np.ix_(t,t)].astype('float64'); B=K[np.ix_(v,t)].astype('float64')
 if method=='ridge':
  # Center using fitting samples. This is equivalent to fitting an unregularized intercept.
  prior=cnt/cnt.sum()
  ca=A.mean(axis=0); cen=ca.mean()
  A=A-ca[:,None]-ca[None,:]+cen
  B=B-B.mean(axis=1,keepdims=True)-ca[None,:]+cen
  wt=(cnt.mean()/cnt[true])**power
  fit=linalg.solve(A+np.diag(reg/wt),Y-prior,assume_a='pos',check_finite=False)
  q=B@fit
  return q+prior*.55
 if method=='prototype':
  mean=Y/cnt; q=B@mean
  diag=np.einsum('ij,ij->j',mean,A@mean)
  return q/np.sqrt(np.maximum(diag,1e-7))
 return np.column_stack([SVC(C=reg,kernel='precomputed').fit(A,Y[:,c],sample_weight=(cnt.mean()/cnt[true])**power).decision_function(B) for c in range(k)])
def decode(z,cnt,mode,temp,power):
 prior=cnt/cnt.sum()
 p=softmax(z/temp+np.log(prior)[None,:]*power,axis=1)
 if mode=='argmax': return p.argmax(1)
 desired=len(z)*prior
 num=np.floor(desired).astype(int)
 num[np.argsort(num-desired,kind='stable')[:len(z)-num.sum()]]+=1
 # I-projection calibrates the summed expected class frequencies.
 for _ in range(30):
  p=p*(desired/np.maximum(p.sum(0),1e-12))
  p=p/np.maximum(p.sum(1,keepdims=True),1e-12)
 if mode=='soft':
  # Fixed-point update for expected F1 with free predicted frequencies.
  q=(p/prior**.5).argmax(1)
  for _ in range(10):
   oh=np.eye(k)[q]; dc=oh.sum(0)+desired; tp=(p*oh).sum(0)
   gain=p/dc-tp/dc**2
   q=gain.argmax(1)
  return q
 if mode=='greedy':
  q=p.argmax(1)
  pick=np.eye(k)[q]
  tp=(p*pick).sum(0)
  dc=pick.sum(0)+desired
  order=np.argsort(-p.max(1),kind='stable')
  for _ in range(8):
   change=0
   for i in order:
    j=q[i]
    add=(p[i]-tp/dc)/(dc+1)
    drop=((tp[j]-p[i,j])/(dc[j]-1)-tp[j]/dc[j])
    add[j]=-np.inf
    h=int(add.argmax())
    if add[h]+drop>1e-10:
     dc[j]-=1; tp[j]-=p[i,j]
     dc[h]+=1; tp[h]+=p[i,h]
     q[i]=h; change+=1
   if not change: break
  return q
 cols=np.repeat(np.arange(k),num)
 utility=(p/desired) if mode=='macro' else np.log(np.maximum(p,1e-12))
 ri,ci=linear_sum_assignment(-utility[:,cols])
 pred=np.empty(len(z),int); pred[ri]=cols[ci]
 return pred
def metric(p):
 a=accuracy_score(y,p); b=f1_score(y,p,average='macro')
 return b,a
def oof(K,method,power,reg):
 z=np.empty((n,k))
 for t,v in S:
  z[v]=scores(K,t,v,method,power,reg)
 return z
def predict(z,mode,temp,power):
 p=np.zeros(n,int)
 for t,v in S:
  p[v]=decode(z[v],np.bincount(y[t],minlength=k),mode,temp,power)
 return p
def standardized(z):
 z=z-z.mean(axis=1,keepdims=True)
 return z/max(np.std(z),1e-9)
def run():
 out={}
 trainp={}
 def log(name,p,note):
  pr,re,f,s=precision_recall_fscore_support(y,p,labels=np.arange(k),zero_division=0)
  out[name]=dict(f1=float(f.mean()),acc=float(accuracy_score(y,p)),bacc=float(re.mean()),precision=pr.tolist(),recall=re.tolist(),class_f1=f.tolist(),cm=confusion_matrix(y,p).tolist(),fold_f1=[float(f1_score(y[v],p[v],average='macro')) for tr,v in S],note=note)
  trainp[name]=p
  print(name,*(round(out[name][i],4) for i in ('f1','acc','bacc')),note,flush=True)
 maj=np.empty(n,int)
 for t,v in S: maj[v]=np.argmax(np.bincount(y[t]))
 log('majority',maj,'Each fitting fold majority')
 if not Path('.work/trad.npz').exists(): np.savez('.work/trad.npz',g=traditional())
 K={'traditional':tuple(np.load('.work/trad.npz')['g'])}
 for name in ('resnet18','convnext','dino','dinobase','dinoreg','clip','clip16'):
  g=deep(name)
  if g is not None: K[name]=g
 configs=[('ridge',0.,.1),('ridge',.55,.1),('ridge',.8,.3),('ridge',.55,.025),('svm',.55,3.),('svm',0.,3.),('prototype',0.,0.)]
 candidates={}
 used={}
 head_scale={}
 tests={}
 for name,g in K.items():
  fam=[]
  for group,kg in enumerate(g):
   for method,power,reg in configs:
    z=oof(kg,method,power,reg)
    if group==0 and method=='ridge' and power in (0.,.55) and reg==.1:
     log(name+('_plain' if power==0. else '_weighted'),z.argmax(1), (method,group,power,reg))
    fam.append((metric(z.argmax(1))[0],(group,method,power,reg),z))
  fam.sort(key=lambda r:r[0],reverse=True)
  candidates[name]=fam
  chosen=fam[:3]
  used[name]=[q[1] for q in chosen]
  head_scale[name]=[float(np.std(z-z.mean(1,keepdims=True))) for _,_,z in chosen]
  zb=np.mean([standardized(q[2]) for q in chosen],axis=0)
  # Scale each fitted head using out-of-fold scale, to preserve stage comparability.
  zz=[]
  for _,(group,method,power,reg),z in chosen:
   xz=scores(g[group],qall,vtest,method,power,reg)
   zz.append((xz-xz.mean(1,keepdims=True))/np.std(z-z.mean(1,keepdims=True)))
  tests[name]=np.mean(zz,axis=0)
  log(name,zb.argmax(1),used[name])
  candidates[name]=zb
 if all(Path(f'.work/cnn{i}.npz').exists() for i in range(5)):
  z=np.zeros((n,k))
  for j in range(5):
   f=np.load(f'.work/cnn{j}.npz')
   z[f['v']]=f['p'][-2:].mean(0)
  log('cnn',z.argmax(1),'36 epochs, mean of epochs 27 and 36, original plus horizontal flip')
 arch=[i for i in ('resnet18','convnext','dino','dinobase','dinoreg','clip','clip16') if i in candidates]
 if not arch: arch=['traditional']
 fusion={}
 for name,ww in (('best_single',[float(i==max(arch,key=lambda a:out[a]['f1'])) for i in arch]),('uniform',[1]*len(arch)),('strong',[{'dino':3,'dinobase':4,'dinoreg':3,'clip':4,'clip16':5,'convnext':2,'resnet18':1}.get(i,1) for i in arch]),('dino_heavy',[{'dino':3,'dinobase':5,'dinoreg':3,'clip':4,'clip16':5,'convnext':1,'resnet18':0}.get(i,1) for i in arch])):
  if not sum(ww): continue
  log('fusion_'+name,np.average([candidates[i] for i in arch],axis=0,weights=ww).argmax(1),dict(zip(arch,ww)))
  fusion[name]=(np.average([candidates[i] for i in arch],axis=0,weights=ww),np.average([tests[i] for i in arch],axis=0,weights=ww))
 text_variants=[]
 for name in ('clip','clip16'):
  if not Path(f'.work/{name}_text.npy').exists(): continue
  all_scores=np.load(f'.work/{name}_text.npy').astype('float64')
  all_scores-=all_scores.mean(1,keepdims=True)
  all_scores/=np.std(all_scores[:n])
  log(name+'_zero',all_scores[:n].argmax(1),'12 templates and class synonyms')
  text_variants.append((name,all_scores))
 if text_variants:
  semantic=np.mean([z for _,z in text_variants],axis=0)
  np.save('.work/semantic_scores.npy',semantic)
  raw=(semantic[:n],semantic[n:])
  fusion['clip_zero']=raw
  for base in ('strong','dino_heavy','uniform'):
   if base not in fusion: continue
   for w in (.24,.46,.68):
    key=f'{base}_text{int(w*100)}'
    fusion[key]=tuple((1-w)*z+w*t for z,t in zip(fusion[base],raw))
    log('fusion_'+key,fusion[key][0].argmax(1),{'base':base,'text_weight':w})
  log('fusion_clip_zero',raw[0].argmax(1),{'text_weight':1.0})
 selected=[]
 for name,(z,zt) in fusion.items():
  modes=[('argmax',.45,p) for p in (0.,-.3,.3,.55,.85)]+[(m,t,.55) for m in ('macro','log','soft','greedy') for t in (.10,.16,.24,.36,.52)]
  for mode,temp,power in modes:
   p=predict(z,mode,temp,power)
   selected.append((*metric(p),name,mode,temp,power,p,zt))
 selected.sort(key=lambda f:f[:2],reverse=True)
 best=selected[0]
 for mode in ('argmax','macro','log','soft','greedy'):
  s=next(row for row in selected if row[3]==mode)
  log('decode_'+mode,s[6],s[2:6])
 print('TOP', [r[:6] for r in selected[:15]],flush=True)
 f,a,name,m,t,p,yhat,zt=best
 log('final',yhat,(name,m,t,p))
 q=decode(zt,np.bincount(y,minlength=k),m,t,p)
 df=pd.read_csv('student_package/sample_submission.csv')
 assert len(df)==len(q)==378 and df.image_id.is_unique and set(q).issubset(set(range(10)))
 assert set(df.image_id)=={a.stem for a in Path('student_package/test').glob('*.png')}
 df['label']=q; df.to_csv('submission.csv',index=False,lineterminator='\n')
 np.savez('.work/predictions.npz',**trainp,test=q,test_scores=zt)
 with open('.work/results.json','w',encoding='utf8') as f: json.dump(dict(models=out,used=used,head_scale=head_scale,counts=np.bincount(y).tolist(),test_counts=np.bincount(q,minlength=k).tolist(),rank=[r[:6] for r in selected],scales={a:[b.stem for b in sorted(Path('.work').glob(a+'_*.npz'))] for a in arch}),f,indent=2)
if __name__=='__main__': run()

