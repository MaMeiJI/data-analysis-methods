"""Run alongside logit.py and titanic_pipeline.py, with the course CSVs."""
from logit import train, y, ultimate_clean, design, fit, StratifiedKFold
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
a=ultimate_clean(train)
for c in ['Age','Fare','SibSp','Parch']:
    print(c,a[c].isna().sum())
print(a.assign(outcome=y).groupby(['Pclass','Sex']).agg({'outcome':['count','sum'],'Age':['count','median']}))
print(a.assign(outcome=y).groupby(a.Age.isna()).outcome.agg(['size','sum']))
# Column order in design: intercept, Sex,...,Has_Cabin,Small,Large,Boy, one-hot groups
settings=[(7,8,9),(9,),(7,8),()]
scores=[]
for seed in range(42,52):
    preds=np.zeros((4,len(y)),dtype=int)
    for t,v in StratifiedKFold(5,shuffle=True,random_state=seed).split(train,y):
        X,Z=design(train.iloc[t],train.iloc[v],2)
        assert X.shape[1]==16
        for j,exclude in enumerate(settings):
            keep=np.delete(np.arange(16),list(exclude))
            preds[j,v]=fit(X[:,keep],y[t],Z[:,keep],32,.05,42)[0]
    scores.append([[accuracy_score(y,p),f1_score(y,p)] for p in preds])
    if seed==42:
        print('confusion',[confusion_matrix(y,p).tolist() for p in preds])
scores=np.array(scores)*100
print('ablation',scores.mean(0),scores.std(0,ddof=1))
print('paired',np.round(scores[:,:,0],3))
fig,ax=plt.subplots(figsize=(7,2.55))
for j,name in enumerate(['Base','Family','Boy','Both']):
    ax.plot(range(42,52),scores[:,j,0],marker=['o','s','^','D'][j],ms=4,label=name)
ax.set(xticks=range(42,52),xlabel='Split seed',ylabel='OOF accuracy (%)')
ax.legend(ncol=4,fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.19))
ax.grid(alpha=.2);fig.tight_layout();fig.savefig('splits.png',dpi=300)
from titanic_pipeline import NumpyMLP,arch,X_train_scaled,X_test_scaled,y_train_vec,y_test,KNeighborsClassifier
net=NumpyMLP(arch,seed=42)
p,cache=net.forward(X_train_scaled)
g=net.backward(y_train_vec,cache)
for name,group in [('W',net.weights),('b',net.biases)]:
    for label,A in group.items():
        errors=[]
        for ix in np.ndindex(A.shape):
            orig=A[ix]; vals=[]
            for sign in [1,-1]:
                A[ix]=orig+sign*1e-5
                vals.append(net.compute_bce_loss(y_train_vec,net.forward(X_train_scaled)[0]))
            A[ix]=orig
            errors.append(abs((vals[0]-vals[1])/2e-5-g['d'+label][ix]))
        print(label,len(errors),np.max(errors),np.median(errors))
net.train(X_train_scaled,y_train_vec,epochs=2000,lr=.01)
mlp=net.predict(X_test_scaled)[0].ravel()
knn=KNeighborsClassifier(n_neighbors=11).fit(X_train_scaled,y_train_vec.ravel())
votes=np.rint(knn.predict_proba(X_test_scaled)[:,1]*11).astype(int)
kn=votes>=6
for i in range(6):
    z=np.minimum(votes,11-votes)==i
    print('vote',i,z.sum(),sum(kn[z]==y_test[z]),sum(mlp[z]==y_test[z]),sum(kn[z]!=mlp[z]))
for method in ['uniform','distance']:
    for k in [3,5,7,11]:
        pred=KNeighborsClassifier(n_neighbors=k,weights=method).fit(X_train_scaled,y_train_vec.ravel()).predict(X_test_scaled)
        print(method,k,accuracy_score(y_test,pred),f1_score(y_test,pred),confusion_matrix(y_test,pred).ravel())

