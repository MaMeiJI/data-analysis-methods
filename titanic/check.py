from titanic_pipeline import *
from scipy.stats import binomtest
for lr in [.01,.1]:
    scores=[]
    for seed in [42,43,44,45,46]:
        model=NumpyMLP(arch,seed=seed)
        model.train(X_train_scaled,y_train_vec,epochs=2000,lr=lr)
        p=model.predict(X_test_scaled)[0].ravel()
        scores.append((accuracy_score(y_test,p),f1_score(y_test,p)))
        if seed==42 and lr==.01:
            a=y_pred_knn.ravel()==y_test
            b=p==y_test
            u,v=sum(a&~b),sum(~a&b)
            print(u,v,binomtest(u,u+v).pvalue, sum(~a&~b))
    print(lr,scores,np.mean(scores,0),np.std(scores,0,ddof=1))
