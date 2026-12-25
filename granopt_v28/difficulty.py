"""Predict relative model skills and charges from joint difficulty indicators."""
import numpy as np

from granopt_v26.prepare import SIZE
from granopt_v27.calibrate import Estimate, fit as fit_base, relative


def design(x, style):
    # Region-centered scores, costs and their agreement across competing experts.
    prior, bill = x[:2].astype(float)
    active = x[19] > 0
    n = active.sum(1, keepdims=True).clip(1)
    qs = x[[2,5,7,9,11,13,15,17]].astype(float)
    cs = x[[3,6,8,10,12,14,16,18]].astype(float)
    dz = qs-prior
    dc = np.arcsinh(cs / bill.clip(1.e-6)) - np.arcsinh(1.)
    def average(a):
        return (a*active).sum(2)/n.T
    hard = np.column_stack([average(dz).T, average(dc).T, style])
    return np.column_stack([hard, np.square(hard), dz[0], dc[0], dz.mean(0), dc.mean(0),
                            dz.std(0), dc.std(0), dz[0]*dc[0]])


def fit(d, style, g, x, penalty):
    base = fit_base(d,g,x)
    heads = []
    labels = np.unique(d.task)
    for j, name in enumerate(labels):
        ix = np.flatnonzero(g == j)
        a = design(x[:,ix],style[ix])
        mu = a.mean(0)
        sd = a.std(0).clip(.01)
        a = ((a-mu)/sd).clip(-4.,4.)
        ok = d.available[ix] & (x[19,ix] > 0)
        scale = (d.task==name).sum()*len(labels)*SIZE/(100*len(d.task))
        # Learn differences relative to contemporaneous regional priors, using
        # only observations for available candidates. Costs stay in monetary units.
        y = relative(d.y[ix] - x[0,ix],ok)
        price = np.where(ok, d.cost[ix]*scale - x[1,ix], 0.)
        targets = np.column_stack([y,price])
        # Effective rank is controlled relative to the empirical kernel trace.
        covariance = a.T @ a
        covariance.flat[::len(covariance)+1] += penalty*np.trace(covariance)/len(ix) + 1.e-6
        weights = np.linalg.solve(covariance, a.T @ targets)
        heads.append(dict(mean=mu.tolist(), scale=sd.tolist(), weights=weights.tolist()))
    return dict(base=base, heads=heads)


def predict(learned, style, group, x, allowed):
    base = Estimate.predict(learned["base"],group,x,allowed)
    q, c = x[0].astype(float), x[1].astype(float)
    for j in np.unique(group):
        ix = np.flatnonzero(group == j)
        head = learned["heads"][j]
        a = design(x[:,ix],style[ix])
        b = ((a - head["mean"])/head["scale"]).clip(-4.,4.)
        u, v = np.split(b @ head["weights"],2,axis=1)
        q[ix] += u
        c[ix] += v
    return base, q, np.maximum(.125*x[1],c)


def combine(prediction, alpha, beta):
    e,q,c = prediction
    return Estimate(e.prior, e.prices, (1-alpha)*e.scores+alpha*q,
                    (1-beta)*e.bills+beta*c, e.uncertainty, e.allowed)
