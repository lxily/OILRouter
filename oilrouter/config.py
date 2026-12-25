"""Public profile, price and preference schema."""

import math
import re
from dataclasses import dataclass

import numpy as np
import yaml

from .storage import ROOT

CONFIG = ROOT / "config.yaml"


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError("Duplicate configuration key")
        return result


def check_keys(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value) <= set(required) | set(
        optional
    ):
        raise ValueError(f"Expected {required} with optional {optional}")


def number(x, lo, hi):
    return type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi


@dataclass(frozen=True)
class Profile:
    calls: int
    caution: float
    agreement: float = 0.0

    def __post_init__(self):
        if (
            type(self.calls) is not int
            or not 1 <= self.calls <= 13
            or not number(self.caution, 0, 4)
            or not number(self.agreement, 0, 2)
            or (self.calls == 1 and self.agreement)
        ):
            raise ValueError("Check calls, caution and agreement")

    def prior(self, neutral, cautious):
        if self.caution == 2:
            return cautious
        return neutral + (self.caution / 2) * (cautious - neutral)


@dataclass(frozen=True)
class Catalog:
    spec: dict
    profiles: dict
    rates: tuple

    @classmethod
    def load(cls, path=CONFIG):
        return cls.parse(yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueLoader))

    @classmethod
    def parse(cls, spec):
        check_keys(spec, ("grid", "profiles", "adaptive", "preferences", "default"))
        grid = spec["grid"]
        keys = ("log2_min", "log2_max", "per_octave")
        check_keys(grid, keys)
        lo, hi, step = (grid[k] for k in keys)
        if (
            not all(type(x) is int for x in (lo, hi, step))
            or not -16 <= lo < hi <= 16
            or not 1 <= step <= 32
        ):
            raise ValueError("Invalid price grid")
        rates = (0.0, *np.exp2(np.arange(lo * step, hi * step + 1) / step).tolist(), None)
        profiles, prefs = spec["profiles"], spec["preferences"]
        for block in (profiles, prefs):
            if (
                not isinstance(block, dict)
                or not block
                or not all(isinstance(k, str) and re.fullmatch("[a-z][a-z0-9_]*", k) for k in block)
            ):
                raise ValueError("Use lower case profile and preference names")
        if (
            set(profiles) & set(prefs)
            or (set(profiles) | set(prefs)) & {"adaptive", "minimum"}
            or spec["default"] not in prefs
            or not all(number(w, 0, 1) for w in prefs.values())
        ):
            raise ValueError("Invalid preference, name collision or missing default")
        for item in profiles.values():
            check_keys(item, ("calls", "caution"), ("agreement",))
        parsed = {k: Profile(**v) for k, v in profiles.items()}
        if len(set(parsed.values())) != len(parsed):
            raise ValueError("Repeated profile")
        opts = spec["adaptive"]
        check_keys(opts, ("anchor", "shift_octaves", "uncertainty"))
        if (
            opts["anchor"] not in profiles
            or not number(opts["shift_octaves"], 0, 3)
            or not number(opts["uncertainty"], 0, 5)
        ):
            raise ValueError("Invalid adaptive policy")
        return cls(spec, parsed, rates)

    @property
    def families(self):
        return (*self.profiles, "adaptive")

    @property
    def points(self):
        return {
            f"{name}@{p:.9g}": (i, j)
            for i, name in enumerate(self.families)
            for j, p in enumerate(self.rates[:-1])
        } | {"minimum": (0, len(self.rates) - 1)}

    @property
    def names(self):
        return [*self.points, *self.spec["preferences"]]

    @property
    def shift(self):
        return round(self.spec["adaptive"]["shift_octaves"] * self.spec["grid"]["per_octave"])
