"""Nonlinear reply calibration and empirical values of replacement options."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from granopt_v29.transfer import distill
from . import probe


def features(base,x,cols):
    z=(x-np.asarray(base["mean"])[cols])/np.asarray(base["scale"])[cols]
    return np.round(np.concatenate([x,z.clip(-4.,4.)],axis=-1),6)


def train(cfg,d,x,ix,seed):
    opts=cfg.spec["reply"]
    ok=d.available[ix]
    linear=probe.fit(cfg,d,x,ix)
    target=probe.center(d.y[ix],ok)
    target=(target-target.sum(0)/ok.sum(0).clip(1))*ok
    n,m=ok.shape
    xx=features(linear,x[ix],np.arange(m))
    a=xx[ok]
    b=target[ok]
    rows=np.nonzero(ok)[0]
    def tree(i):
        return HistGradientBoostingRegressor(max_iter=opts["iterations"],max_leaf_nodes=opts["leaves"],
            early_stopping=False,random_state=seed,l2_regularization=opts["ridge"],
            min_samples_leaf=max(12,round(np.sqrt(len(i))))).fit(a[i],b[i])
    # Keep all the replies for a prompt in the same calibration block.
    cv=np.zeros_like(b)
    for tr,va in KFold(opts["folds"],shuffle=True,random_state=seed).split(ok):
        valid=np.isin(rows,va)
        learner=tree(np.flatnonzero(~valid))
        cv[valid]=learner.predict(a[valid])
    model=tree(np.arange(len(a)))
    full=np.zeros_like(target)
    full[ok]=model.predict(a)
    offset=full.sum(0)/ok.sum(0).clip(1)
    # Estimate reliability on held-out training replies. Shrink individual
    # slopes toward the region using a prior measured in observations.
    preds=np.zeros_like(target)
    preds[ok]=cv
    preds=(preds-preds.sum(0)/ok.sum(0).clip(1))*ok
    ss=(preds*preds).sum(0)
    xy=(preds*target).sum(0)
    slope=np.clip(xy.sum()/max(ss.sum(),1.e-8),0.,1.5)
    shrink=opts["smoothing"]*np.mean(ss/ok.sum(0).clip(1))+1.e-6
    weight=np.clip((xy+shrink*slope)/(ss+shrink),0.,1.5)
    # The linear term is retained on sparse groups and the boosted correction
    # gains weight as the region grows.
    mix=n/(n+opts["smoothing"])
    confidence=preds*weight*mix+(1.-mix)*probe.residual(linear,np.arange(m),x[ix])
    bins=[]
    for j in range(m):
        sample=confidence[ok[:,j],j]
        bins.append(np.sort(sample-sample.mean()).tolist() if len(sample) else [0.])
    return dict(linear=linear,offset=offset.tolist(),scale=(mix*weight).tolist(),blend=1.-mix,
                tree=distill(model),distribution=bins)


def evaluate(model,features):
    """Vectorized evaluator for finite feature matrices and numerical trees."""
    inp=features.reshape(-1,features.shape[-1])
    out=np.full(len(inp),model["intercept"])
    rows=np.arange(len(inp))
    for t in model["trees"]:
        column,threshold,left,right,values=map(np.asarray,t)
        node=np.zeros(len(inp),int)
        for _ in range(len(left)):
            mask=left[node]!=0
            if not mask.any():
                break
            a=node[mask]
            node[mask]=np.where(inp[rows[mask],column[a]]<=threshold[a],left[a],right[a])
        out+=values[node]
    return out.reshape(features.shape[:-1])


def value_one(model,z):
    total=model["intercept"]
    for feature,threshold,left,right,v in model["trees"]:
        j=0
        while left[j]!=0:
            j=left[j] if z[feature[j]]<=threshold[j] else right[j]
        total+=v[j]
    return total


def corrections(head,x):
    cols=np.arange(x.shape[1])
    linear=head["linear"]
    z=features(linear,x,cols)
    y=evaluate(head["tree"],z)
    return (y-head["offset"])*head["scale"]+head["blend"]*probe.residual(linear,cols,x)


def observe(head,col,x):
    base=head["linear"]
    z=((x-base["mean"][col])/base["scale"][col]).clip(-4.,4.)
    v=value_one(head["tree"],np.round(np.r_[x,z],6))
    return ((v-head["offset"][col])*head["scale"][col]+head["blend"]*
            np.einsum("p,p->",z,base["weights"][col]))


def survival(gap,distribution):
    """Compute E[(gap + residual)+] exactly on a sorted empirical distribution."""
    x=np.asarray(distribution)
    pos=np.searchsorted(x,-gap)
    suffix=np.r_[np.cumsum(x[::-1])[::-1],0.]
    return ((len(x)-pos)*gap+suffix[pos])/len(x)


def schedule(cfg,q,c,valid,groups,heads):
    rates=np.array([p for p in cfg.rates if p is not None])
    n,m=q.shape
    if not valid.any(1).all():
        raise ValueError("Empty pool")
    utility=np.where(valid,q-rates[:,None,None]*c,-np.inf)
    direct=utility.argmax(2)
    best=utility.max(2)
    runner=np.partition(utility,-2,axis=2)[:,:,-2] if m>1 else np.full(best.shape,-np.inf)
    value=best.copy()
    first=direct.copy()
    for g in np.unique(groups):
        i=np.flatnonzero(groups==g)
        for j,sample in enumerate(heads[g]["distribution"]):
            if sample[0]==sample[-1]:
                continue
            other=np.where((direct[:,i]==j)&np.isfinite(runner[:,i]),runner[:,i],best[:,i])
            change=survival(q[i,j]-other,sample)-rates[:,None]*c[i,j]+other
            improve=(change>value[:,i]+1.e-9)&valid[i,j]&np.isfinite(runner[:,i])
            value[:,i]=np.where(improve,change,value[:,i])
            first[:,i]=np.where(improve,j,first[:,i])
    k=np.arange(len(rates))[:,None]
    ix=np.arange(n)
    utility[k,ix,first]=-np.inf
    second=utility.argmax(2)
    active=(value>best+1.e-9)&np.isfinite(runner)
    second=np.where(active,second,first)
    cut=np.where(active,utility[k,ix,second]-q[ix,first],0.)
    last=np.where(valid,-c,-np.inf).argmax(1)
    return (np.vstack([first,last]).astype(np.int16),np.vstack([second,last]).astype(np.int16),
            np.vstack([cut,np.zeros(n)]))
