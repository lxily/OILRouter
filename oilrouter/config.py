"""Public profile, price and preference schema."""

import math
import re
from dataclasses import dataclass

import numpy as np
import yaml

from .storage import ROOT

CONFIG = ROOT / "config.yaml"
FRONTIER = ROOT / "frontier.yaml"


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # Check explicit keys before SafeLoader expands inherited YAML defaults.
        keys = [key.value for key, _ in node.value]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate configuration key")
        return super().construct_mapping(node, deep)


def check_keys(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value) <= set(required) | set(
        optional
    ):
        raise ValueError(f"Expected {required} with optional {optional}")


def number(x, lo, hi):
    return type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi


def preference(item):
    scope = None
    if isinstance(item, dict):
        check_keys(item, ("weight", "matching"))
        scope = item["matching"]
        if type(scope) is not bool:
            raise ValueError("Expected a boolean matching scope")
        item = item["weight"]
    if not number(item, 0, 1):
        raise ValueError("Invalid cost weight")
    return item, scope


@dataclass(frozen=True)
class PriceGrid:
    log2_min: int
    log2_max: int
    per_octave: int

    @classmethod
    def parse(cls, spec):
        check_keys(spec, ("log2_min", "log2_max", "per_octave"))
        return cls(**spec)

    def __post_init__(self):
        lo, hi, step = self.log2_min, self.log2_max, self.per_octave
        if (
            not all(type(x) is int for x in (lo, hi, step))
            or not -16 <= lo < hi <= 16
            or not 1 <= step <= 96
            or (hi - lo) * step > 1024
        ):
            raise ValueError("Invalid price grid")

    def rates(self):
        k = self.per_octave
        return (0.0, *np.exp2(np.arange(self.log2_min * k, self.log2_max * k + 1) / k).tolist())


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
class Search(Profile):
    """Use signal-dependent offers, a continuation model, or both."""

    calibration: float = 0.0
    feedback: float = 0.0
    guard: float | None = None
    opening: float = 1.0
    rerank: bool = False
    stride: int = 1
    match: float = 0.0
    rescue: float = 0.0
    reprice: float = 0.0
    confidence: float = 1.0
    hold: float = 0.0
    relative: float = 0.0
    prices: PriceGrid | None = None
    refine: PriceGrid | None = None

    @classmethod
    def parse(cls, spec):
        check_keys(
            spec,
            ("calls", "caution"),
            (
                "agreement",
                "calibration",
                "feedback",
                "guard",
                "opening",
                "rerank",
                "stride",
                "match",
                "rescue",
                "reprice",
                "confidence",
                "hold",
                "relative",
                "prices",
                "refine",
            ),
        )
        spec = dict(spec)
        for key in ("prices", "refine"):
            if key in spec:
                spec[key] = PriceGrid.parse(spec[key])
        return cls(**spec)

    @property
    def matching(self):
        return bool(self.match or self.rescue or self.reprice)

    def grid(self, rates):
        if self.prices is not None:
            base = self.prices.rates()
        else:
            base = (rates[0], *rates[1 : -2 : self.stride], rates[-2])
        if self.refine is None:
            return base
        return tuple(sorted(set(base).union(self.refine.rates())))

    def __post_init__(self):
        super().__post_init__()
        if (
            self.calls < 2
            or not number(self.calibration, 0, 1)
            or not number(self.opening, 0.25, 4)
            or not number(self.feedback, 0, 3)
            or not number(self.match, 0, 1)
            or not number(self.rescue, 0, 1)
            or not number(self.reprice, 0, 1)
            or not number(self.confidence, 0, 2)
            or not number(self.hold, 0, 1)
            or not number(self.relative, 0, 1)
            or (self.refine is not None and not isinstance(self.refine, PriceGrid))
            or type(self.rerank) is not bool
            or type(self.stride) is not int
            or not 1 <= self.stride <= 32
            or (
                self.prices is not None
                and (not isinstance(self.prices, PriceGrid) or self.stride != 1)
            )
            or (self.rerank and self.agreement != 1)
            or (self.guard is not None and not number(self.guard, -1, 1))
        ):
            raise ValueError("Invalid search parameters")


@dataclass(frozen=True)
class Catalog:
    spec: dict
    profiles: dict
    rates: tuple

    @classmethod
    def load(cls, path=CONFIG):
        def read(file):
            return yaml.load(file.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)

        spec = read(path)
        if isinstance(spec, dict) and "include_frontier" in spec:
            include = spec.pop("include_frontier")
            if type(include) is not bool:
                raise ValueError("Expected a boolean include_frontier")
            if include:
                outer = read(path.with_name(FRONTIER.name))
                check_keys(
                    outer, ("grid", "profiles", "adaptive", "preferences"), ("search", "parity")
                )
                if set(outer).intersection(spec):
                    raise ValueError("Duplicate frontier settings")
                spec.update(outer)
        return cls.parse(spec)

    @classmethod
    def parse(cls, spec):
        choices = set()
        if isinstance(spec, dict) and "learned" in spec:
            opts = spec["learned"]
            check_keys(opts, ("trials", "points"))
            if (
                type(opts["trials"]) is not int
                or not 1 <= opts["trials"] <= 255
                or type(opts["points"]) is not int
                or not 0 <= opts["points"] <= 169
            ):
                raise ValueError("Invalid learned search size")
            choices.update(("auto", "robust"))
            if "profiles" not in spec:
                check_keys(spec, ("default", "learned"))
                if spec["default"] not in choices:
                    raise ValueError("Missing learned default")
                return cls(spec, {}, ())
        check_keys(
            spec,
            ("grid", "profiles", "adaptive", "preferences", "default"),
            ("search", "parity", "learned"),
        )
        rates = (*PriceGrid.parse(spec["grid"]).rates(), None)
        profiles, prefs = spec["profiles"], spec["preferences"]
        search = spec.get("search", {})
        parity = spec.get("parity", {})
        used = {"adaptive", "minimum", "learned"} | choices
        for key in ("profiles", "preferences", "search", "parity"):
            if key not in spec:
                continue
            block = spec[key]
            if (
                not isinstance(block, dict)
                or not block
                or not all(isinstance(k, str) and re.fullmatch("[a-z][a-z0-9_]*", k) for k in block)
            ):
                raise ValueError("Use lower case profile and preference names")
            if used.intersection(block):
                raise ValueError("Duplicate setting name")
            used.update(block)
        if spec["default"] not in set(prefs) | set(parity) | choices:
            raise ValueError("Missing default")
        if not all(number(x, 0, 5) for x in parity.values()):
            raise ValueError("Invalid uncertainty multiplier")
        for item in profiles.values():
            check_keys(item, ("calls", "caution"), ("agreement",))
        parsed = {k: Profile(**v) for k, v in profiles.items()}
        variants = [Search.parse(v) for v in search.values()]
        for item in prefs.values():
            _, scope = preference(item)
            if scope and not any(v.matching for v in variants):
                raise ValueError("No matching settings for this preference")
        if len(set(variants)) != len(variants):
            raise ValueError("Repeated search profile")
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
        base = (*self.profiles, "adaptive", *self.search) if self.profiles else ()
        return (*base, "learned") if self.learned_names else base

    @property
    def search(self):
        return {k: Search.parse(v) for k, v in self.spec.get("search", {}).items()}

    @property
    def points(self):
        if not self.profiles:
            return {}
        basic = {
            f"{name}@{p:.9g}": (i, j)
            for i, name in enumerate((*self.profiles, "adaptive"))
            for j, p in enumerate(self.rates[:-1])
        } | {"minimum": (0, len(self.rates) - 1)}
        return basic | {
            f"{name}@{p:.9g}": (i, j)
            for i, (name, profile) in enumerate(self.search.items(), len(self.profiles) + 1)
            for j, p in enumerate(profile.grid(self.rates))
        }

    @property
    def learned_names(self):
        if "learned" not in self.spec:
            return []
        count = self.spec["learned"]["points"]
        return ["auto", "robust", *(f"learned@{i}" for i in range(count))]

    def learned_indices(self, fitted):
        """Use the full fitted curve for decisions even when only a subset is exported."""
        count = self.spec["learned"]["points"]
        n = len(fitted["rates"])
        if count > n - 1:
            raise ValueError("Too many curve samples")
        samples = np.linspace(1, n - 1, count).round().astype(int).tolist()
        return dict(
            zip(
                self.learned_names,
                [fitted["selected"]["auto"], fitted["selected"]["robust"], *samples],
                strict=True,
            )
        )

    def learned_actions(self, fitted):
        indices = self.learned_indices(fitted)
        slots = {j: i for i, j in enumerate(sorted(set(indices.values())))}
        prices = tuple(fitted["rates"][j] for j in slots)
        family = len(self.profiles) + 1 + len(self.search)
        actions = {key: (family, slots[j]) for key, j in indices.items()}
        return prices, actions

    @property
    def names(self):
        return [
            *self.points,
            *self.spec.get("preferences", {}),
            *self.spec.get("parity", {}),
            *self.learned_names,
        ]

    @property
    def shift(self):
        return round(self.spec["adaptive"]["shift_octaves"] * self.spec["grid"]["per_octave"])
