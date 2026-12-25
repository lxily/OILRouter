"""Reservation prices for sequential model search, using empirical reply gains."""
import numpy as np


def inverse(cost, sample):
    """For an ordered gain sample solve mean(max(gain - cutoff, 0)) = cost."""
    gains=np.asarray(sample,float)[::-1]
    cost=np.asarray(cost,float)
    if (not len(gains) or (np.diff(gains)>0).any() or not np.isfinite(gains).all()
            or not np.isfinite(cost).all() or (cost<0).any()):
        raise ValueError("Invalid reservation problem")
    n=len(gains)
    sums=gains.cumsum()
    count=np.arange(1,n+1)
    breaks=(sums-count*gains)/n
    k=np.searchsorted(np.maximum.accumulate(breaks),cost,side="right").clip(1,n)
    return (sums[k-1]-n*cost)/k


def schedules(cfg,q,c,valid,groups,distributions,depth):
    """Search order is fixed before observing replies. Only the stopping time adapts."""
    rates=np.asarray(cfg.rates[:-1])
    n,m=q.shape
    if (not valid.any(1).all() or not 1<=depth<=m
            or not np.isfinite(c).all() or (c<0).any()):
        raise ValueError("Invalid pool or prices")
    value=np.full((len(cfg.rates),n,m),-np.inf)
    for g in np.unique(groups):
        i=np.flatnonzero(groups==g)
        for j,sample in enumerate(distributions[g]):
            paid=rates[:,None]*c[i,j]
            value[:-1,i,j]=np.where(valid[i,j],q[i,j]+inverse(paid,sample),-np.inf)
    cheapest=np.where(valid,c,np.inf).argmin(1)
    value[-1,np.arange(n),cheapest]=0.
    ids=np.argsort(-value,axis=2,kind="stable")[:,:,:depth].astype(np.int16)
    thresholds=np.take_along_axis(value,ids,axis=2)
    return ids,thresholds


def trace(q,observed,plan,charges,checkpoints):
    """Replay the prefix at each depth without looking ahead at later answers."""
    order,thresholds=plan
    rows=np.arange(len(q))
    chosen=np.full(order.shape[:2],-1,np.int16)
    bill=np.zeros(chosen.shape)
    count=np.zeros(chosen.shape,np.int16)
    best=np.full(chosen.shape,-np.inf)
    picked,paid,lengths=[],[],[]
    for k in range(order.shape[2]):
        j=order[:,:,k]
        live=thresholds[:,:,k]>best
        value=np.where(live,q[rows,j]+observed[rows,j],-np.inf)
        change=value>best
        chosen[change]=j[change]
        best[change]=value[change]
        bill+=np.where(live,charges[rows,j],0.)
        count+=live
        if k+1 in checkpoints:
            picked.append(chosen.copy())
            paid.append(bill.copy())
            lengths.append(count.copy())
    return np.stack(picked),np.stack(paid),np.stack(lengths)
