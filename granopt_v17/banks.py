"""Per-scenario accounting of realized and predicted paired changes on training folds."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from granopt.common import LOCAL, digest
from granopt.data import reference, task_weights
from granopt.experiments import load_training
from granopt_v8.prepare import save
from granopt_v16.prepare import CASES, partitions

from .offers import menus
from .prepare import SETTINGS, config, evidence_id, evidence_path


@dataclass
class Bank:
    gain: np.ndarray
    saving: np.ndarray
    variance: np.ndarray
    byfold: np.ndarray
    changes: np.ndarray
    forecast: np.ndarray
    predicted_saving: np.ndarray


def revision(seed):
    inputs = [SETTINGS, Path(__file__), Path(__file__).with_name("offers.py")]
    return sha256((evidence_id(seed) + "".join(digest(f) for f in inputs)).encode()).hexdigest()


def bank_path(seed, mode, i):
    return LOCAL / "v17" / str(seed) / (revision(seed) + f"-{mode}-{i}-bank.npz")


def statistics(data, offers, fold):
    rows = np.arange(len(fold))
    table = offers.table
    source = table[0]
    if not data.available[rows, table].all():
        raise ValueError("Ineligible model in allocation")
    bill = data.cost[rows, source].sum()
    ref = data.cost[rows, reference(data.available, data.ref)].sum()
    if not bill > 0:
        raise ValueError("Non-positive source bill")
    w = task_weights(data.task)
    dy = w * (data.y[rows, table] - data.y[rows, source])
    dc = (data.cost[rows, source] - data.cost[rows, table]) / bill
    if not np.isfinite(dy).all() or not np.isfinite(dc).all():
        raise ValueError("Unobserved decision")
    d = 2 * len(np.unique(data.task))
    k = len(table)
    f = int(fold.max() + 1)
    gain, saving, variance, changes, forecast, predicted = np.zeros((6, d, k))
    byfold = np.zeros((d, k, f))
    if (offers.block < 0).any() or (offers.block >= d).any():
        raise ValueError("Invalid directed region")
    for g in range(d):
        s = offers.block == g
        gain[g] = dy[:, s].sum(axis=1)
        saving[g] = dc[:, s].sum(axis=1)
        variance[g] = (dy[:, s] ** 2).sum(axis=1)
        changes[g] = (table[:, s] != source[s]).sum(axis=1) / len(rows)
        forecast[g] = offers.forecast[:, s] @ w[s]
        predicted[g] = (offers.saving[:, s] @ w[s]) * ref / bill
        for j in range(f):
            byfold[g, :, j] = f * dy[:, s & (fold == j)].sum(axis=1)
    return Bank(gain, saving, variance, byfold, changes, forecast, predicted)


def read(f, case, name):
    return Bank(*(f[f"{case}_{name}_{key}"] for key in Bank.__annotations__))


def build(seed, mode, i, data, cfg):
    output = {}
    for case in [*CASES, *(["outer"] if mode != "full" else [])]:
        with np.load(evidence_path(seed, mode, i, case)) as f:
            ix = f["ix"]
            controls = f["controls"]
            parent = f["parent"]
            if "parent" in output and not np.array_equal(output["parent"], parent):
                raise ValueError("Mismatched base policy")
            output["parent"] = parent
            if case == "outer":
                output.update(ix=ix, controls=controls)
            else:
                train = data.take(ix)
                fold = f["fold"]
            for name, offers in menus(
                f["parts"],
                f["groups"],
                parent,
                controls,
                f["old"],
                f["revised"],
                data.available[ix],
                cfg,
            ):
                if case == "outer":
                    output[name + "_table"] = offers.table
                    output[name + "_block"] = offers.block
                else:
                    bank = statistics(train, offers, fold)
                    output.update({f"{case}_{name}_{k}": v for k, v in vars(bank).items()})
    return output


def banks(seed):
    with threadpool_limits(limits=1):
        data = load_training(seed)
        for mode, i in partitions():
            file = bank_path(seed, mode, i)
            if not file.exists():
                save(file, build(seed, mode, i, data, config()["search"]))
            print("Bank", seed, mode, i, flush=True)
