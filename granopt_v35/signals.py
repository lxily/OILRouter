"""Training replies are the only source for fitting answer models."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from granopt.common import ROOT, SEEDS, digest, write_json
from .prepare import HOME
from .core import RUN
from .reply import Context, observe, pairwise


def signature(seed):
    names=("granopt_v30/replies.py","granopt_v35/prepare.py","granopt_v35/signals.py",
           "granopt_v35/reply.py")
    return dict(source={name:digest(ROOT/name) for name in names},
                input=digest(HOME/str(seed)/"train.jsonl"))


def compute(seed):
    path=RUN/str(seed)
    path.mkdir(exist_ok=True,parents=True)
    stamp=signature(seed)
    text,rel=[],[]
    with (HOME/str(seed)/"train.jsonl").open("rb") as f:
        for line in f:
            prompt,raw=json.loads(line)
            context=Context.make(prompt)
            a=[observe(context,s) for s in raw]
            text.append(np.stack([v.features for v in a]))
            rel.append(pairwise(a))
    if stamp!=signature(seed):
        raise ValueError("Training inputs changed")
    np.savez(path/"signals.npz",text=np.stack(text),relation=np.stack(rel))
    write_json(path/"signals.json",dict(seed=seed,source=stamp,arrays=digest(path/"signals.npz")))
    print("Trained text features",seed,len(text),flush=True)


def train(workers=5):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(compute,SEEDS))


if __name__=="__main__":
    train()
