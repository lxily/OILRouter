"""Learn shared response and cost corrections across models and regions."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from granopt_v26.prepare import SIZE
from granopt_v27.calibrate import QUALITY, relative


def design(x, style):
    # Use only support statistics, regardless of which candidates the caller permits.
    valid = x[19] > 0
    skill, price = x[:2].astype(float)
    denom = np.maximum(1.e-6, price)
    count = valid.sum(1).clip(1)
    def average(a):
        return np.where(valid, a, 0.).sum(1) / count
    def column(a):
        return np.broadcast_to(a[:, None], skill.shape)
    ds = x[QUALITY] - skill
    dc = np.arcsinh(x[[j+1 for j in QUALITY]] / denom) - np.arcsinh(1.)
    cols = [skill, relative(skill, valid), np.log1p(x[19]),
            np.log(denom), np.log(denom/column(average(denom)).clip(1.e-6)), x[4]]
    for panel in (ds, dc):
        cols.extend([panel.mean(0), panel.std(0)])
        for j in (0, 1, 3, 4, 6):
            cols.extend([relative(panel[j], valid), column(average(panel[j]))])
    cols.extend(column(a) for a in style.T)
    return np.round(np.stack(cols, axis=-1), 5)


def distill(model):
    """Store only numeric splits and leaves. No executable model objects in JSON."""
    trees = []
    for tree, in model._predictors:
        a = tree.nodes
        trees.append([a[k].tolist() for k in ("feature_idx","num_threshold","left","right","value")])
    return dict(intercept=float(model._baseline_prediction.item()), trees=trees)


def evaluate(panel, learned):
    rows = np.arange(len(panel))
    total = np.full(len(rows), learned["intercept"], float)
    for tree in learned["trees"]:
        feature, threshold, left, right, value = map(np.asarray, tree)
        # sklearn numbers internal children after their parent. Leaf index zero
        # is also a valid constant tree.
        ix = np.zeros(len(rows), int)
        while (go := left[ix] != 0).any():
            i = rows[go]
            j = ix[i]
            ix[i] = np.where(panel[i,feature[j]] <= threshold[j], left[j], right[j])
        total += value[ix]
    return total


def fit(data, style, x, options):
    features = design(x, style)
    valid = (x[19] > 0) & data.available
    z = features[valid]
    _, region, freq = np.unique(data.task, return_inverse=True, return_counts=True)
    scale = len(freq)*SIZE*freq[region,None]/(100*len(region))
    # Downweight large domains without giving very small domains excessive leverage.
    weight = np.broadcast_to(1/np.sqrt(freq[region,None]), valid.shape)[valid]
    weight /= weight.mean()
    change = relative(data.y - x[0], valid)[valid]
    ratio = (data.cost[valid]*np.broadcast_to(scale,valid.shape)[valid]/x[1][valid].clip(1.e-6))
    def learn(target):
        model = HistGradientBoostingRegressor(random_state=0, early_stopping=False,
                    max_iter=options["iterations"], max_leaf_nodes=options["leaves"],
                    min_samples_leaf=options["min_leaf"], l2_regularization=options["ridge"])
        model.fit(z, target, sample_weight=weight)
        head = distill(model)
        check = z[::max(1,len(z)//128)]
        np.testing.assert_allclose(model.predict(check), evaluate(check,head), atol=1.e-12)
        return head
    return dict(gain=learn(change), charge=learn(ratio.clip(max=8.)-1.))


def predict(head, style, x):
    z = design(x, style)
    inputs = z.reshape(-1,z.shape[-1])
    gain = evaluate(inputs, head["gain"]).reshape(x[0].shape)
    delta = evaluate(inputs, head["charge"]).reshape(x[1].shape)
    return x[0] + gain, x[1] * np.maximum(.125, 1. + delta)
