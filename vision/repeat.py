from eval import *
S2=list(StratifiedKFold(5,shuffle=True,random_state=1487).split(y,y))
def load():
 R=json.load(open('.work/results.json',encoding='utf-8'))
 return R,{a:deep(a,R['scales'][a]) for a in R['used'] if a!='traditional'}
def fitheads(t,v,R,G):
 fam={}
 for name,g in G.items():
  res=[]
  for (group,method,power,reg),scale in zip(R['used'][name],R['head_scale'][name]):
   score=scores(g[group],t,v,method,power,reg)
   res.append((score-score.mean(1,keepdims=True))/scale)
  fam[name]=np.mean(res,axis=0)
 return fam
def graph(t,v,G,arch,w,top,tau):
 idx=np.r_[t,v]
 g=np.average([G[a][0][np.ix_(idx,idx)] for a in arch],axis=0,weights=w)
 np.fill_diagonal(g,-1.)
 g=g[len(t):]
 ni=np.argpartition(g,-top,axis=1)[:,-top:]
 q=softmax(np.take_along_axis(g,ni,axis=1)/tau,axis=1)
 z=np.zeros_like(g)
 np.put_along_axis(z,ni,q,axis=1)
 return z
def flow(z,L,true,prior,mix):
 p=softmax(z/.24+np.log(prior)*.40,axis=1)
 base=p.copy()
 one=np.eye(10)[true]
 for _ in range(15):
  avg=L@np.concatenate([one,p],axis=0)
  p=(1-mix)*base+mix*avg
 return .24*(np.log(p.clip(1e-8))-.4*np.log(prior))
def fam_spec(selected,R,G):
 text=0.
 if selected=='clip_zero':
  base='dino_heavy'; text=1.
 elif '_text' in selected:
  base,w=selected.split('_text'); text=int(w)/100
 else: base=selected
 W=R['models']['fusion_'+base]['note']
 arch=list(G); weights=[W[a] for a in arch]
 return arch,weights,text
def run2():
 R,G=load()
 selected,mode,temp,power=R['models']['final']['note']
 arch,w,text=fam_spec(selected,R,G)
 Ztext=None
 if text:
  Ztext=np.load('.work/semantic_scores.npy')
 alts=[(0.,12,.025)]+[(mix,top,tau) for mix in (.12,.25,.40) for top in (12,30) for tau in (.025,.055)]
 def gather(splits):
  preds={alt:np.zeros(n,dtype=int) for alt in alts}
  for t,v in splits:
   Z=fitheads(t,v,R,G); z=np.average([Z[a] for a in arch],axis=0,weights=w)
   if text: z=(1-text)*z+text*Ztext[v]
   cnt=np.bincount(y[t]); prior=cnt/cnt.sum()
   for mix,top,tau in alts:
    zz=flow(z,graph(t,v,G,arch,w,top,tau),y[t],prior,mix) if mix else z
    preds[(mix,top,tau)][v]=decode(zz,cnt,mode,temp,power)
  return preds
 A=gather(S); B=gather(S2)
 rows=[]
 old=np.load('.work/predictions.npz')['final']
 assert np.array_equal(old,A[alts[0]]),'Repeat pipeline mismatch'
 for alt in alts:
  row=dict(params=alt,primary=metric(A[alt]),repeat=metric(B[alt]))
  rows.append(row)
  print(row,flush=True)
 json.dump(rows,open('.work/repeat.json','w'),indent=2)
if __name__=='__main__': run2()
