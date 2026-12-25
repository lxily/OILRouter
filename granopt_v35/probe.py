"""Value of information for a paid initial reply followed by a possible replacement."""
import numpy as np
from scipy.special import ndtr


def center(a,mask):
    avg=np.where(mask,a,0.).sum(1)/mask.sum(1).clip(1)
    return np.where(mask,a-avg[:,None],0.)


def solve(gram,rhs,ridge):
    penalty=ridge*np.trace(gram)/max(1,len(gram))+1.e-5
    return np.linalg.solve(gram+np.eye(len(gram))*penalty,rhs)


def fit(cfg,d,x,ix):
    opts=cfg.spec["probe"]
    ok=d.available[ix]
    z=x[ix]
    y=center(d.y[ix],ok)
    n,m,p=z.shape
    freq=ok.sum(0).clip(1)
    mu=np.einsum("nm,nmp->mp",ok,z)/freq[:,None]
    a=(z-mu)*ok[:,:,None]
    sd=np.sqrt((a*a).sum(0)/freq[:,None]).clip(.04)
    a=(a/sd).clip(-4.,4.)
    y=(y-y.sum(0)/freq)*ok
    gram=np.einsum("nmp,nmq->mpq",a,a,optimize=True)
    rhs=np.einsum("nmp,nm->mp",a,y)
    # A shared slope shrinks each responder's regularized fit. Sparse groups
    # lean more strongly on the shared relationship.
    common=solve(gram.sum(0),rhs.sum(0),opts["ridge"])
    beta=[]
    for j in range(m):
        strength=opts["pooled"]*freq[j]/(freq[j]+p)
        specific=solve(gram[j],rhs[j],opts["ridge"])
        beta.append(strength*specific+(1.-strength)*common)
    beta=np.stack(beta)
    residual=np.einsum("nmp,mp->nm",a,beta)
    sigma=np.sqrt((residual**2).sum(0)/freq)
    noise=np.sqrt((y**2).sum(0)/freq)
    # Remove training noise from the estimated spread of the option value.
    floor=noise*noise*p/(freq*(1.+opts["ridge"])**2)
    shrink=np.sqrt(np.maximum(0.,1.-floor/(sigma**2+1.e-10)))
    beta*=shrink[:,None]
    sigma*=shrink
    return dict(mean=mu.tolist(),scale=sd.tolist(),weights=beta.tolist(),sigma=sigma.tolist())


def residual(head,model,x):
    a=((x-np.asarray(head["mean"])[model])/np.asarray(head["scale"])[model]).clip(-4.,4.)
    return np.einsum("...p,...p->...",a,np.asarray(head["weights"])[model])


def option(gap,sigma):
    """Expected positive part for a centered normal residual, including zero variance."""
    z=gap/np.maximum(sigma,1.e-10)
    return gap*ndtr(z)+sigma*np.exp(-.5*z*z)/np.sqrt(2*np.pi)


def schedule(cfg,q,c,valid,group,heads):
    """Compare buying information with simply taking the best direct option."""
    n,m=q.shape
    if not valid.any(1).all():
        raise ValueError("Empty choice set")
    spread=np.array([h["sigma"] for h in heads])[group]
    rows=np.arange(n)
    primary,backup,threshold=[],[],[]
    for rate in cfg.rates:
        utility=np.where(valid,-c if rate is None else q-rate*c,-np.inf)
        direct=utility.argmax(1)
        if rate is None:
            primary.append(direct)
            backup.append(direct)
            threshold.append(np.zeros(n))
            continue
        best=utility[rows,direct].copy()
        utility[rows,direct]=-np.inf
        second=utility.argmax(1)
        runner=utility[rows,second]
        other=np.broadcast_to(best[:,None],(n,m)).copy()
        other[rows,direct]=np.where(np.isfinite(runner),runner,best)
        delta=q-other
        # After paying for i, only the potential backup j still carries a charge.
        value=other+option(delta,spread)-rate*c
        value=np.where(valid & (spread>0),value,-np.inf)
        probe=value.argmax(1)
        worth=(value[rows,probe]>best+1.e-9)&np.isfinite(runner)
        first=np.where(worth,probe,direct)
        last=np.where(worth & (first==direct),second,direct)
        primary.append(first)
        backup.append(last)
        threshold.append(-delta[rows,first])
    return np.stack(primary).astype(np.int16),np.stack(backup).astype(np.int16),np.stack(threshold)


def simulate(d,txt,group,heads,plans,ix):
    primary,backup,cut=plans
    # Reuse identical first replies within the training fold.
    corrections=np.zeros_like(d.y[ix])
    for j,head in enumerate(heads):
        i=np.flatnonzero(group==j)
        cols=np.arange(d.y.shape[1])
        corrections[i]=residual(head,cols,txt[ix[i]])
    replace=(primary!=backup)&(corrections[np.arange(len(ix)),primary]<cut)
    final=np.where(replace,backup,primary)
    paid=d.cost[ix,primary]+np.where(replace,d.cost[ix,backup],0.)
    return final,paid,replace
