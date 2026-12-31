"""Lazy response access for live requests and offline replay of the same policy."""

import numpy as np

from .answers import Context, observe, similarity
from .model.confidence import observe as correction
from .search import Evidence


class PaidAnswers(Evidence):
    """Share an immutable reply across sweeps. Each trajectory still pays for its own calls."""

    def __init__(self, prompts, fetch, groups, trees, agreement, valid):
        self.fetch = fetch
        self.prompts = prompts
        self.groups = groups
        self.trees = trees
        self.agreement = agreement
        self.valid = valid
        self.contexts = {}
        self.replies = {}
        n, self.width = valid.shape
        super().__init__(
            np.full((n, self.width), np.nan),
            None,
            np.full((n, self.width, self.width), np.nan),
            np.full((n, self.width, self.width, 5), np.nan),
        )

    def reveal(self, rows, models, prefix):
        m = self.width
        if not self.valid[rows, models].all():
            raise ValueError("Ineligible model")
        ix = rows * m + models
        for key in np.unique(ix):
            i, j = divmod(int(key), m)
            if (i, j) in self.replies:
                continue
            if i not in self.contexts:
                self.contexts[i] = Context.make(self.prompts[i])
            reply = observe(self.contexts[i], self.fetch(i, j))
            self.replies[i, j] = reply
            if self.text is None:
                self.text = np.full((*self.valid.shape, len(reply.features)), np.nan)
            self.text[i, j] = reply.features
            self.observed[i, j] = correction(self.trees[self.groups[i]], j, reply.features)
        if prefix.shape[1]:
            unknown = np.isnan(self.links[rows[:, None], models[:, None], prefix])
            for key in np.unique((ix[:, None] * m + prefix)[unknown]):
                row_model, k = divmod(int(key), m)
                i, j = divmod(row_model, m)
                head = self.agreement[self.groups[i]]
                a, b, c, d, e = similarity(self.replies[i, j], self.replies[i, k])
                for u, v, z in [(j, k, [a, b, c, d, e]), (k, j, [a, b, c, e, d])]:
                    self.relation[i, u, v] = z
                    self.links[i, u, v] = (
                        np.einsum("i,i->", z, head["weights"]) - head["offset"][u, v]
                    )
