"""One routing implementation for online calls and benchmark replay."""

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from .answers import Context, observe, pairwise
from .benchmark import clean
from .config import Catalog, Search
from .features import ENCODING, encode_prompts, fields, lexical
from .model import confidence
from .model.agreement import DISCOUNT
from .model.calibration import estimates
from .model.experts import Features, Model, kernel
from .model.feedback import Feedback
from .model.prediction import Batch, predict
from .paid import PaidAnswers
from .policy import schedule
from .search import Batch as SearchBatch
from .search import search
from .storage import BACKBONE, CACHE, RUN, read_json


def similarity(query, support):
    # BLAS accumulates a float32 matrix-vector product differently from a
    # batch product. Widen the semantic dot product before the kernel casts
    # back to float32 so that neighbor ranks and stopping scores stay stable.
    wide = Features(query.x.astype(np.float64, copy=False), query.words, query.style, query.gate)
    return kernel(wide, support)


def resolve(cfg, policy, region):
    """Compile all names including the configured preferences to (profile, price index)."""
    points = cfg.points
    table = {}
    for name, (p, k) in points.items():
        table[name] = (p, k) if p != len(cfg.profiles) else tuple(policy["choices"][region][k])
    for key, target in policy["presets"].items():
        table[key] = table[target]
    if "learned" in policy:
        table.update(cfg.learned_actions(policy["learned"])[1])
    return table


def replay(profiles, plans, tree, head, prompt, allowed, fetch, actions):
    """Only cache deterministic work for the identical prompt and ordered prefix."""
    context = None
    replies, correction, ranked, solved = {}, {}, {}, {}

    def paid(j):
        nonlocal context
        if j not in replies:
            if context is None:
                context = Context.make(prompt)
            replies[j] = observe(context, fetch(j))
            correction[j] = confidence.observe(tree, j, replies[j].features)

    def run(p, k):
        profile = profiles[p]
        q, order, limit = plans[p]
        calls = ()
        chosen, best = -1, -np.inf
        for pos, candidate in enumerate(order[k]):
            if limit[k, pos] <= best:
                break
            j = int(candidate)
            if not allowed[j] or j in calls:
                raise ValueError("Repeated or ineligible model")
            calls += (j,)
            # A terminal single call needs no response for offline replay.
            if profile.calls == 1 or (pos == 0 and (order.shape[1] == 1 or limit[k, 1] == -np.inf)):
                return j, calls
            paid(j)
            if not profile.agreement or pos == 0:
                value = q[j] + correction[j]
                if value > best:
                    chosen, best = j, value
                continue
            key = p, calls
            if key not in ranked:
                z = pairwise([replies[m] for m in calls])
                evidence = (
                    np.einsum("ijd,d->ij", z, head["weights"])
                    - head["offset"][np.ix_(calls, calls)]
                )
                np.fill_diagonal(evidence, 0.0)
                values = np.array([q[m] + correction[m] for m in calls])
                values += (profile.agreement * evidence).sum(1) / pos**DISCOUNT
                ix = int(values.argmax())
                ranked[key] = calls[ix], values[ix]
            chosen, best = ranked[key]
        if chosen not in calls:
            raise ValueError("No paid answer")
        return chosen, calls

    for action in actions:
        if action not in solved:
            solved[action] = run(*action)
        yield solved[action]


class Router:
    def __init__(self, seed, state=None):
        if state is None:
            from .manifest import frozen

            state = frozen([seed])
        self.cfg = Catalog.load()
        self.models = state["models"]
        self.names = state["configurations"]
        self.default = state["default"]
        self.profiles = tuple(self.cfg.profiles.values())
        self.ref = self.models.index("gpt-5")
        folder = RUN / str(seed)
        self.policy = read_json(folder / "policy.json")
        self.searches = dict(enumerate(self.cfg.search.values(), len(self.profiles) + 1))
        baseline = Feedback.load(self.policy["feedback"]) if self.searches else None
        self.prices = {p: v.grid(self.cfg.rates) for p, v in self.searches.items()}
        self.heads = dict.fromkeys(self.searches, baseline)
        if "learned" in self.policy:
            fitted = self.policy["learned"]
            p = len(self.profiles) + 1 + len(self.searches)
            self.searches[p] = Search(**fitted["profile"])
            self.prices[p] = self.cfg.learned_actions(fitted)[0]
            self.heads[p] = Feedback.load(fitted["feedback"])
        trained = read_json(folder / "model.json")
        self.cal, self.trees = trained["cal"], trained["trees"]
        self.distributions = [tree["distribution"] for tree in self.trees]
        self.agreement = [{k: np.asarray(v) for k, v in h.items()} for h in trained["agreement"]]
        self.actions = [resolve(self.cfg, self.policy, g) for g in range(len(self.trees))]
        self.experts = Model.load(BACKBONE / str(seed) / "weights.npz")
        cache = CACHE / str(seed)
        with np.load(cache / "train.npz") as data:
            features = Features.make(
                data["x"], sparse.load_npz(cache / "lexical.npz"), data["style"]
            )
            self.support = Batch(features, data["tags"], data["available"])

    def _estimate(self, query):
        pool = query.available
        if (
            pool.shape != (len(query.x.x), len(self.models))
            or pool.dtype != np.bool_
            or not pool.any(1).all()
        ):
            raise ValueError("Invalid candidate set")
        g, x = predict(
            self.experts,
            self.support,
            query,
            lambda j, ix, tr: similarity(query.x.take(ix), self.support.x.take(tr)),
        )
        return g, estimates(self.cal, query.x.style, g, x, pool, self.ref)

    def predict(self, query):
        """Prepare prompt-only inputs for all policies, without loading any replies."""
        g, prior = self._estimate(query)
        plans = [schedule(self.cfg, p, *prior, g, self.distributions) for p in self.profiles]
        return SearchBatch(*prior, g), plans

    def search_block(self, batch, prompts, fetch):
        """Vectorize all dynamic settings over a bounded block of requests."""
        bank = PaidAnswers(prompts, fetch, batch.group, self.trees, self.agreement, batch.valid)
        return {
            p: search(
                batch,
                bank,
                profile,
                self.prices[p],
                self.distributions,
                self.heads[p],
            )
            for p, profile in self.searches.items()
        }

    def replay(self, group, rows, prompt, allowed, fetch, names, dynamic, index):
        actions = [self.actions[group][n] for n in names]
        fixed = replay(
            self.profiles,
            rows,
            self.trees[group],
            self.agreement[group],
            prompt,
            allowed,
            fetch,
            (act for act in actions if act[0] not in dynamic),
        )
        for p, k in actions:
            yield dynamic[p].result(k, index) if p in dynamic else next(fixed)

    def execute(self, batch, prompt, fetch, name):
        """Run a single setting against a single fresh response store."""
        group = batch.group[0]
        family, price = self.actions[group][name]
        if family in self.searches:
            profile = self.searches[family]
            rate = self.prices[family][price]
            bank = PaidAnswers(
                [prompt],
                lambda i, j: fetch(j),
                batch.group,
                self.trees,
                self.agreement,
                batch.valid,
            )
            return search(
                batch, bank, profile, [rate], self.distributions, self.heads[family]
            ).result(0, 0)
        profile = self.profiles[family]
        plan = schedule(
            self.cfg,
            profile,
            batch.neutral,
            batch.cautious,
            batch.cost,
            batch.valid,
            batch.group,
            self.distributions,
            price_index=price,
        )
        return next(
            replay(
                (profile,),
                (plan.row(0),),
                self.trees[group],
                self.agreement[group],
                prompt,
                batch.valid[0],
                fetch,
                [(0, 0)],
            )
        )

    def route(self, prompt, call, candidates=None, setting=None):
        """Call a model by name and return the final answer's model plus all charged IDs."""
        name = self.default if setting is None else setting
        pool = self.models if candidates is None else list(candidates)
        if name not in self.names or not pool or set(pool) - set(self.models):
            raise ValueError("Unknown setting or model")
        allowed = np.isin(self.models, pool)
        with threadpool_limits(1):
            x = Features.make(encode_prompts([prompt], ENCODING), *lexical([prompt]))
            groups, prior = self._estimate(Batch(x, fields([prompt]), allowed[None]))
        log = []

        def fetch(j):
            log.append(j)
            return clean(call(self.models[j]))

        answer, calls = self.execute(SearchBatch(*prior, groups), prompt, fetch, name)
        if not log:
            fetch(answer)
        if tuple(log) != calls:
            raise ValueError("Charges differ from serving log")
        return dict(model=self.models[answer], calls=[self.models[j] for j in calls])
