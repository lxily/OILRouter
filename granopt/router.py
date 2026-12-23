"""Freeze the selected policy. Runtime inference never accepts dataset or result fields."""

from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from .common import DATA, OUT, digest, read_json, settings, signature, write_json
from .data import reference
from .experiments import Spec, experiment_id, load_training, partition
from .features import encode_prompts
from .optimization import SOLVERS, build_instance
from .predictors import Predictor, actions, assign, cross_fit


@dataclass
class Router:
    models: list[str]
    centers: np.ndarray
    choices: np.ndarray
    penalties: list[float]
    predictor: Predictor | None = None

    def route_features(self, x, available):
        if available.shape != (len(x), len(self.models)):
            raise ValueError("Wrong candidate mask shape")
        ref = self.models.index("gpt-5")
        if not len(self.centers):
            return reference(available, ref)
        groups = assign(x, self.centers)
        pred = None
        if self.predictor is not None:
            pred = self.predictor.actions(x, available, self.penalties)
        return actions(available, ref, pred)[np.arange(len(x)), self.choices[groups]]

    def route(self, prompt, candidates):
        eligible = np.isin(self.models, list(candidates))[None, :]
        if not eligible.any():
            raise ValueError("No eligible candidate")
        x = encode_prompts([prompt], settings())
        return self.models[self.route_features(x, eligible)[0]]

    def save(self, path):
        kwargs = {
            "models": np.array(self.models),
            "centers": self.centers,
            "choices": self.choices,
            "penalties": np.array(self.penalties),
        }
        if self.predictor is not None:
            kwargs.update(
                coef=self.predictor.coef, bias=self.predictor.bias, ref_cost=self.predictor.ref_cost
            )
        np.savez(path, **kwargs)

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            pred = None
            if "coef" in d:
                pred = Predictor(d["coef"], d["bias"], float(d["ref_cost"]))
            return cls(
                d["models"].tolist(), d["centers"], d["choices"], d["penalties"].tolist(), pred
            )


def refit(train, models, options, cfg, seed):
    # A feasible validation setting can be infeasible on the larger refit sample.
    # Try candidates strictly in their training-only rank order.
    cross = None
    instances = {}
    for item in options:
        spec = Spec(**item)
        if spec.exp == "E0":
            router = Router(models, np.empty((0, train.x.shape[1] - 1)), np.empty(0, int), [])
            return router, spec, None, "reference"
        key = spec.k, spec.method
        if key not in instances:
            centers = partition(train.x, spec.k, cfg, seed)
            if spec.method == "B" and cross is None:
                cross = cross_fit(train, cfg, seed)
            table = actions(train.available, train.ref, cross if spec.method == "B" else None)
            instances[key] = centers, build_instance(train, assign(train.x, centers), table, spec.k)
        centers, inst = instances[key]
        solution = SOLVERS[spec.solver](inst, inst.baseline + spec.margin, cfg["time_limit"])
        if solution.choices is None:
            continue
        predictor = Predictor.fit(train, cfg["ridge_alpha"]) if spec.method == "B" else None
        router = Router(models, centers, solution.choices, cfg["penalties"], predictor)
        return router, spec, inst, solution.status
    raise ValueError("Selection missing the reference fallback")


def fit(seeds):
    models = read_json(DATA / "models.json")
    with threadpool_limits(limits=1):
        for seed in seeds:
            folder = OUT / str(seed)
            selection = read_json(folder / "selection.json")
            if selection["id"] != experiment_id(seed) or selection["seed"] != seed:
                raise ValueError("Invalid selection snapshot")
            model, spec, inst, status = refit(
                load_training(seed), models, selection["options"], settings(), seed
            )
            if inst is not None:
                inst.save(folder / "instance.npz")
            path = folder / "policy.npz"
            model.save(path)
            frozen = {
                "seed": seed,
                "spec": spec.__dict__,
                "status": status,
                "policy": digest(path),
                "source": signature(),
                "selection": digest(folder / "selection.json"),
                "features": digest(DATA / "features.json"),
                "split_hash": read_json(OUT / "audit.json")["seeds"][str(seed)]["split_hash"],
                "inference_files": {
                    name: digest(DATA / str(seed) / name) for name in ("queries.npz", "join.json")
                },
            }
            write_json(folder / "frozen.json", frozen)
            print(f"{seed}: frozen {spec.tag} ({status})", flush=True)
