"""One online and offline implementation. Only paid replies can enter a prefix."""
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from granopt.common import read_json
from granopt.features import encode_prompts
from granopt_v26.learner import Features, Model, kernel
from granopt_v26.prepare import ENCODING, lexical
from granopt_v27.forms import fields
from granopt_v27.predict import Batch, predict
from granopt_v27.prepare import CACHE
from granopt_v27.train import RUN as BASE
from granopt_v35 import confidence
from granopt_v35.prepare import clean
from granopt_v35.reply import Context, observe, pairwise
from .config import Catalog
from .fit import MODEL, RUN, estimates
from .policy import schedule


def similarity(query, support):
    # BLAS accumulates a float32 matrix-vector product differently from a
    # batch product. Widen the semantic dot product before the kernel casts
    # back to float32 so that neighbor ranks and stopping scores stay stable.
    wide = Features(query.x.astype(np.float64, copy=False), query.words, query.style, query.gate)
    return kernel(wide, support)


def resolve(cfg, policy, region):
    """Compile all names including the three preferences to (profile, price index)."""
    points = cfg.points
    table = {}
    for name, (p, k) in points.items():
        table[name] = (p, k) if p < len(cfg.profiles) else tuple(policy["choices"][region][k])
    for key, target in policy["presets"].items():
        table[key] = table[target]
    return table


def replay(profiles, plans, tree, head, prompt, allowed, fetch, actions):
    """Only cache deterministic work for the identical prompt and ordered prefix."""
    context = None
    replies, correction, ranked, solved = {}, {}, {}, {}
    discount = MODEL.spec["agreement"]["discount"]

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
                evidence = np.einsum("ijd,d->ij", z, head["weights"]) - head["offset"][np.ix_(calls, calls)]
                np.fill_diagonal(evidence, 0.)
                values = np.array([q[m] + correction[m] for m in calls])
                values += (profile.agreement * evidence).sum(1) / pos**discount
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
            from .release import frozen
            state = frozen([seed])
        self.cfg = Catalog.load()
        self.models = state["models"]
        self.names = state["configurations"]
        self.default = state["default"]
        self.profiles = tuple(self.cfg.profiles.values())
        self.ref = self.models.index("gpt-5")
        folder = RUN / str(seed)
        self.policy = read_json(folder / "policy.json")
        trained = read_json(folder / "model.json")
        self.cal, self.trees = trained["cal"], trained["trees"]
        self.agreement = [{k: np.asarray(v) for k, v in h.items()} for h in trained["agreement"]]
        self.actions = [resolve(self.cfg, self.policy, g) for g in range(len(self.trees))]
        self.experts = Model.load(BASE / str(seed) / "weights.npz")
        cache = CACHE / str(seed)
        with np.load(cache / "train.npz") as data:
            features = Features.make(data["x"], sparse.load_npz(cache / "lexical.npz"), data["style"])
            self.support = Batch(features, data["tags"], data["available"])

    def predict(self, query):
        pool = query.available
        if (pool.shape != (len(query.x.x), len(self.models)) or pool.dtype != np.bool_
                or not pool.any(1).all()):
            raise ValueError("Invalid candidate set")
        g, x = predict(self.experts, self.support, query,
                       lambda j, ix, tr: similarity(query.x.take(ix), self.support.x.take(tr)))
        prior = estimates(self.cal, query.x.style, g, x, pool, self.ref)
        distributions = [tree["distribution"] for tree in self.trees]
        plans = [schedule(self.cfg, p, *prior, g, distributions) for p in self.profiles]
        return g, plans

    def replay(self, group, rows, prompt, allowed, fetch, names):
        actions = (self.actions[group][n] for n in names)
        return replay(self.profiles, rows, self.trees[group], self.agreement[group],
                      prompt, allowed, fetch, actions)

    def route(self, prompt, call, candidates=None, setting=None):
        """Call a model by name and return the final answer's model plus all charged IDs."""
        name = self.default if setting is None else setting
        pool = self.models if candidates is None else list(candidates)
        if name not in self.names or not pool or set(pool) - set(self.models):
            raise ValueError("Unknown setting or model")
        allowed = np.isin(self.models, pool)
        with threadpool_limits(1):
            x = Features.make(encode_prompts([prompt], ENCODING), *lexical([prompt]))
            group, plans = self.predict(Batch(x, fields([prompt]), allowed[None]))
        log = []

        def fetch(j):
            log.append(j)
            return clean(call(self.models[j]))

        answer, calls = next(self.replay(group[0], [p.row(0) for p in plans],
                                         prompt, allowed, fetch, [name]))
        if not log:
            fetch(answer)
        if tuple(log) != calls:
            raise ValueError("Charges differ from serving log")
        return dict(model=self.models[answer], calls=[self.models[j] for j in calls])
