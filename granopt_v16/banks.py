"""Within-partition prediction and accounting for alternative policies."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from granopt.common import LOCAL, ROOT, digest
from granopt.data import reference, task_weights
from granopt_v5.experiment import train_inputs
from granopt_v6.bank import Bank, recipes, summarize
from granopt_v6.bank import config as base_config
from granopt_v7.hybrid import solve
from granopt_v8.prepare import config as old_config
from granopt_v8.prepare import path, save

from .models import Learner
from .prepare import CASES, SETTINGS, base_path, base_revision, config, partitions
from .selector import actions, incumbent


def revision(seed):
    files = [
        SETTINGS,
        Path(__file__),
        *(Path(__file__).with_name(n + ".py") for n in ("models", "selector")),
        *(
            ROOT / p
            for p in ("v6.yaml", "v8.yaml", "granopt_v6/evolution.py", "granopt_v7/hybrid.py")
        ),
    ]
    return sha256((base_revision(seed) + "".join(digest(p) for p in files)).encode()).hexdigest()


def bank_path(seed, mode, i):
    return LOCAL / "v16" / str(seed) / (revision(seed) + f"-{mode}-{i}-bank.npz")


def statistics(data, groups, table, fold):
    rows = np.arange(len(groups))
    ref = reference(data.available, data.ref)
    w = task_weights(data.task)
    bill = data.cost[rows, ref].sum()
    y = data.y[rows, ref]
    delta = w * (data.y[rows, table] - y)
    price = data.cost[rows, table] / bill
    if not np.isfinite(delta).all() or not np.isfinite(price).all():
        raise ValueError("Missing training outcome")
    d, k, f = len(np.unique(data.task)), len(table), int(np.max(fold)) + 1
    gain, cost, var, switch = np.zeros((4, d, k))
    folds = np.zeros((d, k, f))
    for g in range(d):
        sel = groups == g
        gain[g] = delta[:, sel].sum(axis=1)
        cost[g] = price[:, sel].sum(axis=1)
        var[g] = np.square(delta[:, sel] - delta[0, sel]).sum(axis=1)
        switch[g] = (table[:, sel] != table[0, sel]).sum(axis=1) / len(rows)
        for j in range(f):
            folds[g, :, j] = f * delta[:, sel & (fold == j)].sum(axis=1)
    return Bank(gain, cost, var, folds, float(w @ y), float(bill)), switch


def diagnostics(data, train, learner, groups, anchor, estimates):
    """Pooled outer-held errors over eligible directed edges, excluding self-pairs."""
    row = np.arange(len(groups))
    qa, ca, prob, loss, up, save, support = estimates
    ok = data.available & (support > 0)
    ok[row, anchor] = False
    y = data.y
    delta = y[row, anchor, None] - y
    prior = learner.pairs.prior[groups, anchor]

    counts = np.bincount(learner.pairs.labels)
    bill = train.cost[np.arange(len(train.task)), reference(train.available, train.ref)].sum()
    costs = data.cost * (len(counts) * counts[groups, None] / bill)
    saving = costs[row, anchor, None] - costs

    def err(pred, target):
        return float(np.square((pred - target)[ok]).sum())

    return np.array(
        [
            ok.sum(),
            err(learner.factors.quality[groups], y),
            err(qa, y),
            err(prior[:, :, 0], delta > 0),
            err(prob, delta > 0),
            err(prior[:, :, 1], np.maximum(delta, 0)),
            err(loss, np.maximum(delta, 0)),
            err(prior[:, :, 2] - prior[:, :, 1], -delta),
            err(up - loss, -delta),
            err(learner.factors.expense[groups], costs),
            err(ca, costs),
            err(prior[:, :, 3], saving),
            err(save, saving),
        ]
    )


def compute(seed, mode, i, data, z, cfg):
    output = {}
    menu = recipes()
    for case in CASES:
        with np.load(base_path(seed, mode, i, case)) as f:
            ix, groups, parts, fold = (f[k] for k in ("ix", "groups", "parts", "fold"))
        if case == "random":
            train = data.take(ix)
            idx = ix
            raw = summarize(train, groups, parts, fold)
            parent = solve(
                raw, seed, -0.25, old_config()["search"], base_config(), methods=("hybrid",)
            )["hybrid"]["choices"]
            output["parent"] = np.asarray(parent)
        elif not np.array_equal(idx, ix):
            raise ValueError("Mismatched partitions")
        anchor = incumbent(parts, groups, parent, train.available, data.ref, menu)
        estimates = np.empty((7, *train.available.shape))
        for j in np.unique(fold):
            a, b = np.flatnonzero(fold != j), np.flatnonzero(fold == j)
            learn = Learner.fit(train.take(a), z[ix[a]])
            estimates[:, b] = learn.predict(train.x[b], z[ix[b]], groups[b], anchor[b])
        table = actions(parts, groups, parent, train.available, anchor, estimates, cfg, menu)
        bank, switch = statistics(train, groups, table, fold)
        output.update({case + "_" + name: v for name, v in vars(bank).items()})
        output[case + "_switch"] = switch
    if mode != "full":
        with np.load(path(seed, mode, i)) as f:
            test, groups, parts = f["ix"], f["groups"], f["parts_metric"]
            if np.isin(test, f["ids_balanced"]).any() or not np.array_equal(
                np.sort(np.r_[test, ix]), np.arange(len(z))
            ):
                raise ValueError("Invalid outer partition")
        held = data.take(test)
        learn = Learner.fit(train, z[ix])
        anchor = incumbent(parts, groups, parent, held.available, data.ref, menu)
        estimates = learn.predict(held.x, z[test], groups, anchor)
        table = actions(parts, groups, parent, held.available, anchor, estimates, cfg, menu)
        output.update(
            ix=test,
            groups=groups,
            pred=table,
            errors=diagnostics(held, train, learn, groups, anchor, estimates),
        )
    return output


def banks(seed):
    with threadpool_limits(limits=1):
        data, _, z = train_inputs(seed)
        for mode, i in partitions():
            file = bank_path(seed, mode, i)
            if not file.exists():
                save(file, compute(seed, mode, i, data, z, config()["search"]))
            print("Menu", seed, mode, i, flush=True)
