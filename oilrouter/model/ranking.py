"""Re-estimate relative quality within a completed, fully paid set of answers."""

import numpy as np


def features(batch, bank, prior, rows, paths, regions):
    i, slot = np.nonzero(paths >= 0)
    model = paths[i, slot]
    query = rows[i]
    size = (paths >= 0).sum(1)
    n = size[i]
    if (n < 2).any():
        raise ValueError("Ranking needs at least two answers")
    others = paths[i]
    valid = (others >= 0) & (others != model[:, None])

    def center(x):
        return x - np.bincount(i, weights=x)[i] / n

    q = prior[query, model]
    observation = bank.observed[query, model]
    link = np.where(valid, bank.links[query[:, None], model[:, None], others], 0.0)
    vote = link.sum(1) / np.sqrt(n - 1)
    parts = np.column_stack([center(q), center(observation), center(vote)])
    agreement = np.where(
        valid[:, :, None], bank.relation[query[:, None], model[:, None], others], 0.0
    )
    x = np.column_stack(
        [
            parts,
            parts.sum(1),
            q,
            observation,
            vote,
            link.min(1),
            link.max(1),
            n,
            slot,
            batch.neutral[query, model],
            batch.cautious[query, model],
            center(batch.neutral[query, model]),
            agreement.sum(1) / (n - 1)[:, None],
            agreement.max(1),
            np.eye(regions)[batch.group[query]],
            np.eye(prior.shape[1])[model],
            bank.text[query, model],
        ]
    )
    return x, i, slot, model


def rerank(batch, bank, prior, regions, decisions, learner):
    """Collapse identical prefixes across prices for this one profile."""
    path = decisions.path
    rate, row = np.nonzero(path[:, :, 1] >= 0)
    if not len(row):
        return
    unique, inv = np.unique(np.column_stack((row, path[rate, row])), axis=0, return_inverse=True)
    chosen = np.zeros(len(unique), np.int16)
    for start in range(0, len(unique), 4096):
        block = unique[start : start + 4096]
        ids, seq = block[:, 0], block[:, 1:]
        x, i, slot, model = features(batch, bank, prior, ids, seq, regions)
        score = np.full(seq.shape, -np.inf)
        score[i, slot] = x[:, 3] + learner.predict(x)
        chosen[start : start + len(ids)] = seq[np.arange(len(ids)), score.argmax(1)]
    decisions.winner[rate, row] = chosen[inv.ravel()]
