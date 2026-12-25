"""Re-estimate the best already paid answer after each addition to the panel."""
import numpy as np
from .probe import center


def fit(cfg,d,relation,rows):
    opts=cfg.spec["agreement"]
    indices=np.flatnonzero(rows)
    ok=d.available[indices]
    n,m=ok.shape
    valid=ok[:,:,None]&ok[:,None,:]&~np.eye(m,dtype=bool)
    pair=relation[indices]
    # Similarity is a stronger signal for two usually disagreeing models.
    count=valid.sum(0)
    mean=(pair*valid[:,:,:,None]).sum(0)/count.clip(1)[:,:,None]
    global_mean=(mean*count[:,:,None]).sum((0,1))/max(1,count.sum())
    w=count/(count+opts["prior"])
    mu=mean*w[:,:,None]+global_mean*(1.-w[:,:,None])
    y=center(d.y[indices],ok)
    y=y-y.sum(0)/ok.sum(0).clip(1)
    z=(pair-mu)[valid]
    target=np.broadcast_to(y[:,:,None],valid.shape)[valid]
    gram=z.T@z
    gram.flat[::len(gram)+1]+=opts["ridge"]*np.trace(gram)/len(gram)+1.e-5
    beta=np.linalg.solve(gram,z.T@target)
    return dict(offset=np.einsum("ijd,d->ij",mu,beta).tolist(),weights=beta.tolist())


def fit_regions(cfg,d,relation,train):
    return [fit(cfg,d,relation,train&(d.task==t)) for t in np.unique(d.task)]


def evidence(heads,g,relation):
    """Training precomputation. The evaluator computes pairs only after both calls."""
    beta=np.asarray([v["weights"] for v in heads])[g]
    expected=np.asarray([v["offset"] for v in heads])[g]
    return np.einsum("nijd,nd->nij",relation,beta)-expected


def trace(cfg,q,observed,plan,cost,links):
    ids,limit=plan
    n,m=q.shape
    rows=np.arange(n)
    shape=ids.shape[:2]
    best=np.full(shape,-np.inf)
    answer=np.full(shape,-1,np.int16)
    paid=np.zeros(shape)
    count=np.zeros(shape,np.int16)
    alive=np.ones(shape,bool)
    votes=np.zeros(ids.shape)
    for k in range(ids.shape[2]):
        alive&=limit[:,:,k]>best
        if not alive.any():
            break
        current=ids[:,:,k]
        paid+=np.where(alive,cost[rows,current],0.)
        count+=alive
        for i in range(k):
            old=ids[:,:,i]
            votes[:,:,i]+=links[rows,old,current]
            votes[:,:,k]+=links[rows,current,old]
        pool=ids[:,:,:k+1]
        scores=(q+observed)[rows[:,None],pool]+votes[:,:,:k+1]/max(1,k)**cfg.spec["agreement"]["discount"]
        pos=scores.argmax(2)
        chosen=np.take_along_axis(pool,pos[:,:,None],axis=2)[:,:,0]
        answer=np.where(alive,chosen,answer)
        best=np.where(alive,scores.max(2),best)
    if (answer<0).any():
        raise ValueError("No answer")
    return answer,paid,count


def rerank(cfg,head,calls,scores,similarities):
    """Online form. Input contains only the visible responses of models already called."""
    if len(calls)==1:
        return 0,scores[0]
    base=np.asarray(head["offset"])[np.ix_(calls,calls)]
    change=np.einsum("ijd,d->ij",similarities,head["weights"])-base
    np.fill_diagonal(change,0.)
    values=np.asarray(scores)+change.sum(1)/(len(calls)-1)**cfg.spec["agreement"]["discount"]
    j=int(np.argmax(values))
    return j,values[j]
