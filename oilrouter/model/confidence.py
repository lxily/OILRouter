"""Learn response corrections with a regularized linear model and calibrated trees."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

LINEAR = dict(ridge=2, pooled=0.5)
TREE = dict(iterations=64, leaves=12, ridge=12, folds=3, smoothing=32)


def center(a, mask):
    avg = np.where(mask, a, 0.0).sum(1) / mask.sum(1).clip(1)
    return np.where(mask, a - avg[:, None], 0.0)


def solve(gram, rhs, ridge):
    penalty = ridge * np.trace(gram) / max(1, len(gram)) + 1.0e-5
    return np.linalg.solve(gram + np.eye(len(gram)) * penalty, rhs)


def fit_linear(d, x, ix):
    opts = LINEAR
    ok = d.available[ix]
    z = x[ix]
    y = center(d.y[ix], ok)
    n, m, p = z.shape
    freq = ok.sum(0).clip(1)
    mu = np.einsum("nm,nmp->mp", ok, z) / freq[:, None]
    a = (z - mu) * ok[:, :, None]
    sd = np.sqrt((a * a).sum(0) / freq[:, None]).clip(0.04)
    a = (a / sd).clip(-4.0, 4.0)
    y = (y - y.sum(0) / freq) * ok
    gram = np.einsum("nmp,nmq->mpq", a, a, optimize=True)
    rhs = np.einsum("nmp,nm->mp", a, y)
    # A shared slope shrinks each responder's regularized fit. Sparse groups
    # lean more strongly on the shared relationship.
    common = solve(gram.sum(0), rhs.sum(0), opts["ridge"])
    beta = []
    for j in range(m):
        strength = opts["pooled"] * freq[j] / (freq[j] + p)
        specific = solve(gram[j], rhs[j], opts["ridge"])
        beta.append(strength * specific + (1.0 - strength) * common)
    beta = np.stack(beta)
    residual = np.einsum("nmp,mp->nm", a, beta)
    sigma = np.sqrt((residual**2).sum(0) / freq)
    noise = np.sqrt((y**2).sum(0) / freq)
    # Remove training noise from the estimated spread of the option value.
    floor = noise * noise * p / (freq * (1.0 + opts["ridge"]) ** 2)
    shrink = np.sqrt(np.maximum(0.0, 1.0 - floor / (sigma**2 + 1.0e-10)))
    beta *= shrink[:, None]
    return dict(mean=mu.tolist(), scale=sd.tolist(), weights=beta.tolist())


def residual(head, model, x):
    a = ((x - np.asarray(head["mean"])[model]) / np.asarray(head["scale"])[model]).clip(-4.0, 4.0)
    return np.einsum("...p,...p->...", a, np.asarray(head["weights"])[model])


def distill(model):
    """Store only numeric splits and leaves. No executable model objects in JSON."""
    trees = []
    for (tree,) in model._predictors:
        a = tree.nodes
        trees.append(
            [a[k].tolist() for k in ("feature_idx", "num_threshold", "left", "right", "value")]
        )
    return dict(intercept=float(model._baseline_prediction.item()), trees=trees)


def features(base, x, cols):
    z = (x - np.asarray(base["mean"])[cols]) / np.asarray(base["scale"])[cols]
    return np.round(np.concatenate([x, z.clip(-4.0, 4.0)], axis=-1), 6)


def train(d, x, ix, seed):
    opts = TREE
    ok = d.available[ix]
    linear = fit_linear(d, x, ix)
    target = center(d.y[ix], ok)
    target = (target - target.sum(0) / ok.sum(0).clip(1)) * ok
    n, m = ok.shape
    xx = features(linear, x[ix], np.arange(m))
    a = xx[ok]
    b = target[ok]
    rows = np.nonzero(ok)[0]

    def tree(i):
        return HistGradientBoostingRegressor(
            max_iter=opts["iterations"],
            max_leaf_nodes=opts["leaves"],
            early_stopping=False,
            random_state=seed,
            l2_regularization=opts["ridge"],
            min_samples_leaf=max(12, round(np.sqrt(len(i)))),
        ).fit(a[i], b[i])

    # Keep all the replies for a prompt in the same calibration block.
    cv = np.zeros_like(b)
    for tr, va in KFold(opts["folds"], shuffle=True, random_state=seed).split(ok):
        valid = np.isin(rows, va)
        learner = tree(np.flatnonzero(~valid))
        cv[valid] = learner.predict(a[valid])
    model = tree(np.arange(len(a)))
    full = np.zeros_like(target)
    full[ok] = model.predict(a)
    offset = full.sum(0) / ok.sum(0).clip(1)
    # Estimate reliability on held-out training replies. Shrink individual
    # slopes toward the region using a prior measured in observations.
    preds = np.zeros_like(target)
    preds[ok] = cv
    preds = (preds - preds.sum(0) / ok.sum(0).clip(1)) * ok
    ss = (preds * preds).sum(0)
    xy = (preds * target).sum(0)
    slope = np.clip(xy.sum() / max(ss.sum(), 1.0e-8), 0.0, 1.5)
    shrink = opts["smoothing"] * np.mean(ss / ok.sum(0).clip(1)) + 1.0e-6
    weight = np.clip((xy + shrink * slope) / (ss + shrink), 0.0, 1.5)
    # The linear term is retained on sparse groups and the boosted correction
    # gains weight as the region grows.
    mix = n / (n + opts["smoothing"])
    confidence = preds * weight * mix + (1.0 - mix) * residual(linear, np.arange(m), x[ix])
    bins = []
    for j in range(m):
        sample = confidence[ok[:, j], j]
        bins.append(np.sort(sample - sample.mean()).tolist() if len(sample) else [0.0])
    return dict(
        linear=linear,
        offset=offset.tolist(),
        scale=(mix * weight).tolist(),
        blend=1.0 - mix,
        tree=distill(model),
        distribution=bins,
    )


def evaluate(model, features):
    """Vectorized evaluator for finite feature matrices and numerical trees."""
    inp = features.reshape(-1, features.shape[-1])
    out = np.full(len(inp), model["intercept"])
    rows = np.arange(len(inp))
    for t in model["trees"]:
        column, threshold, left, right, values = map(np.asarray, t)
        node = np.zeros(len(inp), int)
        for _ in range(len(left)):
            mask = left[node] != 0
            if not mask.any():
                break
            a = node[mask]
            node[mask] = np.where(inp[rows[mask], column[a]] <= threshold[a], left[a], right[a])
        out += values[node]
    return out.reshape(features.shape[:-1])


def value_one(model, z):
    total = model["intercept"]
    for feature, threshold, left, right, v in model["trees"]:
        j = 0
        while left[j] != 0:
            j = left[j] if z[feature[j]] <= threshold[j] else right[j]
        total += v[j]
    return total


def corrections(head, x):
    cols = np.arange(x.shape[1])
    linear = head["linear"]
    z = features(linear, x, cols)
    y = evaluate(head["tree"], z)
    return (y - head["offset"]) * head["scale"] + head["blend"] * residual(linear, cols, x)


def observe(head, col, x):
    base = head["linear"]
    z = ((x - base["mean"][col]) / base["scale"][col]).clip(-4.0, 4.0)
    v = value_one(head["tree"], np.round(np.r_[x, z], 6))
    return (v - head["offset"][col]) * head["scale"][col] + head["blend"] * np.einsum(
        "p,p->", z, base["weights"][col]
    )
