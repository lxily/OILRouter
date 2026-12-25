"""Common price axis, single-call experts and training diagnostics."""
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from granopt.common import OUT, ROOT, SEEDS, digest, read_json, write_json
from granopt.data import reference, task_weights
from granopt_v26.prepare import SIZE
from granopt_v27.train import OUTER, RUN as BASE, verified
from granopt_v27.predict import load
from granopt_v28.market import calibrate, forecasts, score

RUN=OUT/"v35"
CONFIG=ROOT/"v35.yaml"


@dataclass
class Settings:
    spec: dict
    rates: list

    @classmethod
    def load(cls, path=CONFIG):
        s=yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        grid=s["grid"]
        low,high,k=grid["from"],grid["to"],grid["steps"]
        if (not all(type(x) is int for x in (low,high,k)) or not -16<=low<high<=16
                or not 1<=k<=12 or len(s["regularization"])!=2 or min(s["regularization"])<=0
                or not 0<=s["single"]["joint"]<=1 or not 0<=s["single"]["caution"]<=8):
            raise ValueError("Invalid grid")
        rates=[0.,*np.exp2(np.arange(low*k,high*k+1)/k).tolist(),None]
        return cls(s,rates)

    @property
    def names(self):
        return [f"v{v}-{k:02}" for v in range(31,36) for k in range(len(self.rates))]


def calibrator(cfg,d,style,record,rows):
    models=calibrate(cfg,d.take(rows),style[rows],record["random_g"],record["random"])
    # Fit-only median regional reference spend provides a scale, never a cap.
    valid=d.available[rows,d.ref]
    ref_bill=np.where(valid,d.cost[rows,d.ref],0.)
    groups=d.task[rows]
    scale=len(np.unique(groups))*SIZE/(100*len(rows))
    typical=float(np.median([ref_bill[groups==g].sum()*scale for g in np.unique(groups)]))
    return dict(heads=models,typical=typical)


def predict_prices(cfg, fit, style, group, x, available, ref):
    p=forecasts(fit["heads"],style,group,x,available,ref)
    e,other,extra,confidence=p
    a=cfg.spec["single"]["joint"]
    risk=cfg.spec["single"]["caution"]
    q,c=score(p,(a,a,1.,0,True))
    # For a repeated request form use its partially pooled performance as
    # additional evidence of how competitive the reference itself is.
    fine=x[13].astype(float)
    denom=np.where(e.allowed,fine,-np.inf).max(1).clip(1.e-6)
    local=(fine[:,ref]/denom).clip(0.,1.)[:,None]**2
    maturity=(fit["typical"]/e.prices[:,ref,None].clip(1.e-6)).clip(0.,1.)**.5
    penalty=risk*e.uncertainty
    original=q-penalty*confidence
    cheaper=q-penalty*confidence*maturity
    adjusted=q-penalty*local*maturity
    # Preserve calibrated expert estimates on homogeneous tasks. Allow an
    # extra form-specific correction only for reproducible ability differences.
    active=x[19]>0
    spread=np.where(active,fine-e.prior,0.).std(1,keepdims=True)
    mix=spread/(spread+e.uncertainty.mean(1,keepdims=True)+1.e-6)
    refined=adjusted+.5*mix*(fine-q)
    return [original,cheaper,adjusted,refined],c,e.allowed


def single_path(cfg, quality, costs, allowed):
    return np.stack([np.where(allowed,-costs if p is None else quality-p*costs,
                              -np.inf).argmax(1) for p in cfg.rates]).astype(np.int16)


def measures(d,chosen,paid):
    """Macro points and total USD extrapolated to one full workload."""
    rows=np.arange(len(d.task))
    if (chosen.shape!=paid.shape or chosen.shape[-1]!=len(rows) or (chosen<0).any()
            or not d.available[rows,chosen].all() or not np.isfinite(paid).all()
            or (paid+1.e-10<d.cost[rows,chosen]).any()):
        raise ValueError("Invalid training replay")
    ref=reference(d.available,d.ref)
    weights=100*task_weights(d.task)
    y=d.y[rows,chosen]
    gain=(y-d.y[rows,ref])*weights
    return dict(quality=(y@weights).tolist(),gain=gain.sum(-1).tolist(),
                cost=(paid.sum(-1)*SIZE/len(rows)).tolist(),
                se=np.linalg.norm(gain,axis=-1).tolist(),
                reference=float(d.cost[rows,ref].sum()*SIZE/len(rows)))


def base_signature(seed):
    files=["granopt_v27/calibrate.py","granopt_v28/difficulty.py","granopt_v28/market.py",
           "granopt_v35/core.py"]
    cfg=Settings.load()
    return dict(files={f:digest(ROOT/f) for f in files},base=digest(BASE/str(seed)/"evidence.json"),
                parameters={k:cfg.spec[k] for k in ("grid","regularization","single")})


def train_one(seed):
    with threadpool_limits(1):
        meta=verified(seed)
        stamp=base_signature(seed)
        cfg=Settings.load()
        names,d,b=load(seed)
        if names!=meta["models"]:
            raise ValueError("Model order mismatch")
        n,m=d.y.shape
        group=np.full(n,-1,int)
        fold=np.full(n,-1,int)
        q=np.empty((4,n,m))
        c=np.empty((n,m))
        valid=np.zeros_like(d.available)
        base=BASE/str(seed)
        folder=RUN/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        for j in range(OUTER):
            with np.load(base/f"outer-{j}.npz") as z:
                tr,va=z["train"],z["valid"]
                if (fold[va]>=0).any() or not np.array_equal(np.sort(np.r_[tr,va]),np.arange(n)):
                    raise ValueError("Bad fold")
                fold[va]=j
                group[va]=z["valid_g"]
                heads=calibrator(cfg,d,b.x.style,z,tr)
                q[:,va],c[va],valid[va]=predict_prices(cfg,heads,b.x.style[va],group[va],
                                                        z["scores"],d.available[va],d.ref)
        if (fold<0).any() or not valid.any(1).all():
            raise ValueError("Partial validation")
        ids=np.stack([single_path(cfg,y,c,valid) for y in q])
        values=measures(d,ids,d.cost[np.arange(n),ids])
        with np.load(base/"full.npz") as z:
            np.testing.assert_array_equal(z["train"],np.arange(n))
            full=calibrator(cfg,d,b.x.style,z,np.arange(n))
        if stamp!=base_signature(seed):
            raise ValueError("Inputs changed")
        np.savez(folder/"single.npz",group=group,fold=fold,quality=q,cost=c,allowed=valid,ids=ids)
        write_json(folder/"single.json",dict(seed=seed,source=stamp,head=full,
                validation=values,arrays=digest(folder/"single.npz")))
        print("Trained single-call model",seed,flush=True)


def train(workers=5):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(train_one,SEEDS))


if __name__=="__main__":
    train()
