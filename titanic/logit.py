import pandas as pd
import numpy as np

# ============== 1. 终极数据清洗与特征工程 ==============
def ultimate_clean(df):
    df_clean = df.copy()
    
    # 基础映射
    df_clean['Sex'] = df_clean['Sex'].astype(str).str.strip().str.lower().map({'male': 1, 'man': 1, 'm': 1, 'female': 0, 'woman': 0, 'f': 0}).fillna(1)
    df_clean['Pclass'] = df_clean['Pclass'].astype(str).str.strip().str.lower().map({'1': 1, 'first': 1, '2': 2, 'second': 2, '3': 3, 'third': 3}).fillna(3)
    df_clean['Embarked'] = df_clean['Embarked'].astype(str).str.strip().str.upper().map({'S': 'S', 'SOUTHAMPTON': 'S', 'C': 'C', 'CHERBOURG': 'C', 'Q': 'Q', 'QUEENSTOWN': 'Q'}).fillna('S')
    
    # 异常值过滤
    for col in ['Age', 'Fare', 'SibSp', 'Parch']:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    df_clean.loc[(df_clean['Age'] < 0) | (df_clean['Age'] > 100), 'Age'] = np.nan
    df_clean.loc[(df_clean['Fare'] < 0) | (df_clean['Fare'] > 1000), 'Fare'] = np.nan
    df_clean.loc[(df_clean['SibSp'] < 0) | (df_clean['SibSp'] > 8), 'SibSp'] = np.nan
    df_clean.loc[(df_clean['Parch'] < 0) | (df_clean['Parch'] > 6), 'Parch'] = np.nan
    
    df_clean['Has_Cabin'] = (df_clean['Cabin'].notna() & df_clean['Cabin'].str.strip().str.upper().ne('UNKNOWN')).astype(int)
    df_clean.drop('Cabin', axis=1, inplace=True)
    return df_clean

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score,f1_score
from scipy.special import expit
import matplotlib.pyplot as plt
train=pd.read_csv('titanic_student_train_polluted.csv')
y=train.pop('Survived').values
def design(t,v,level):
    a,b=map(ultimate_clean,[t,v])
    med=a.groupby(['Pclass','Sex']).Age.median()
    fill=a.median(numeric_only=True)
    def matrix(d):
        if level:
            d.Age=d.Age.fillna(d.set_index(['Pclass','Sex']).index.map(med).to_series(index=d.index))
            d.Fare=np.log1p(d.Fare.fillna(fill.Fare))
        d=d.fillna(fill)
        if level>=2:
            size=d.SibSp+d.Parch+1
            d['Small']=size.between(2,4).astype(int)
            d['Large']=(size>=5).astype(int)
            d['Boy']=((d.Age<14)&(d.Sex==1)).astype(int)
        return pd.get_dummies(d,columns=['Pclass','Embarked'],dtype=float)
    A,B=map(matrix,[a,b])
    B=B.reindex(columns=A.columns,fill_value=0)
    if len(t)==445: (A-A.mean()).div(A.std(ddof=0).replace(0,1)).assign(Survived=y).to_csv('clean.csv',index=False)
    return [np.c_[np.ones(len(m)),(m-A.mean())/A.std(ddof=0).replace(0,1)] for m in (A,B)]
def fit(X,Y,Z,batch,lr,seed):
    rng=np.random.default_rng(seed)
    w=np.zeros(X.shape[1]); loss=[]
    for _ in range(100):
        idx=rng.permutation(len(X))
        for j in range(0,len(X),batch):
            s=idx[j:j+batch]; a=X[s]
            w-=lr*(a.T@(expit(a@w)-Y[s]))/len(s)
        loss.append(np.logaddexp(0,(1-2*Y)*(X@w)).mean())
    return Z@w>=0,loss
splits=list(StratifiedKFold(5,shuffle=True,random_state=42).split(train,y))
fig,ax=plt.subplots(figsize=(7,2.7))
for level in range(3):
    data=[design(train.iloc[t],train.iloc[v],level) for t,v in splits]
    for name,b,lr in [('BGD',500,.1),('SGD',1,.005),('Mini-batch',32,.05)]:
        if level<2 and b!=32:continue
        pred=np.zeros_like(y); curves=[]; acc=[]
        for (t,v),(X,Z) in zip(splits,data):
            pred[v],l=fit(X,y[t],Z,b,lr,42)
            curves.append(l);acc.append(accuracy_score(y[v],pred[v]))
        L=np.mean(curves,0)
        print(level,name,np.round([L[0],L[-1],np.mean(acc),np.std(acc,ddof=1),f1_score(y,pred)],5),acc)
        if level==2:ax.plot(range(1,101),L,label=name)
ax.legend(frameon=False);ax.set(xlabel='Epoch',ylabel='Mean training BCE');ax.grid(alpha=.2)
fig.tight_layout();fig.savefig('loss.png',dpi=300)
X,Z=design(train,pd.read_csv('titanic_student_test_polluted.csv'),2)
np.savetxt('features.csv',np.c_[y,X[:,1:]],delimiter=',')
np.savetxt('pred.txt',fit(X,y,Z,32,.05,42)[0],fmt='%d')
print(X.shape)


