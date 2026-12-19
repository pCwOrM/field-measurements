"""NumPy implementation of the original ridge protocol, using only small Gram matrices."""
import numpy as np


def _fit_nested_ridge(x,y):
    # Scaling and clipping are fixed within the outer training set, as in the main comparison.
    mu=x.mean(axis=0)
    sd=x.std(axis=0)
    sd[sd<1.e-8]=1.
    z=np.clip((x-mu)/sd,-20.,20.)
    gram=np.einsum('ik,jk->ij',z,z)
    alphas=np.logspace(-2,5,15)
    folds=np.array_split(np.random.default_rng(12345).permutation(len(y)),5)
    errors=[]
    for j,va in enumerate(folds):
        tr=np.concatenate([f for i,f in enumerate(folds) if i!=j])
        mean=y[tr].mean()
        train=gram[np.ix_(tr,tr)]
        val=gram[np.ix_(va,tr)]
        err=[]
        for a in alphas:
            coef=np.linalg.solve(train+a*np.eye(len(tr)),y[tr]-mean)
            pred=np.einsum('ij,j->i',val,coef)+mean
            err.append(np.mean(np.abs(pred-y[va])))
        errors.append(err)
    alpha=alphas[np.argmin(np.mean(errors,axis=0))]
    coef=np.linalg.solve(gram+alpha*np.eye(len(y)),y-y.mean())
    weight=np.einsum('ij,i->j',z,coef)
    assert np.isfinite(weight).all()
    return weight,mu,sd,y.mean(),alpha


def _predict_ridge(x,weight,mu,sd,mean):
    return np.einsum('ij,j->i',np.clip((x-mu)/sd,-20.,20.),weight)+mean
