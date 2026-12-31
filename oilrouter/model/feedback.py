"""Numeric continuation models and updates from answers already purchased."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor

from .matching import Matcher

# Presence of an answer, length, uncertainty, formatting and completion signals.
TEXT_COLUMNS = (0, 1, 3, 5, 6, 7, 12, 17, 27, 28, 29, 33, 35, 37, 41)


class Continuation:
    """Compile the numeric-only trees produced by confidence.distill."""

    def __init__(self, model):
        self.offset = model["intercept"]
        self.trees = []
        self.width = 0
        self.empty = np.zeros((0, 8), dtype=np.uint32)
        for feature, threshold, left, right, value in model["trees"]:
            n = len(left)
            if n == 0 or not (len(threshold) == len(value) == len(right) == len(feature) == n):
                raise ValueError("Invalid tree size")
            for i, (a, b) in enumerate(zip(left, right, strict=True)):
                if (a, b) != (0, 0) and not (i < a < n and i < b < n):
                    raise ValueError("Invalid child node")
            if min(feature) < 0:
                raise ValueError("Invalid feature")
            self.width = max(self.width, max(feature) + 1)
            nodes = np.zeros(n, dtype=PREDICTOR_RECORD_DTYPE)
            nodes["feature_idx"], nodes["num_threshold"] = feature, threshold
            nodes["left"], nodes["right"], nodes["value"] = left, right, value
            nodes["is_leaf"] = nodes["left"] == 0
            self.trees.append(TreePredictor(nodes, self.empty, self.empty))

    def predict(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] < self.width or not np.isfinite(x).all():
            raise ValueError("Invalid continuation features")
        result = np.full(len(x), self.offset, dtype=float)
        mapping = np.zeros(x.shape[1], dtype=np.uint32)
        for tree in self.trees:
            result += tree.predict(x, self.empty, mapping, 1)
        return result


@dataclass
class Feedback:
    typical: np.ndarray
    intercept: np.ndarray
    slope: np.ndarray
    location: np.ndarray
    spread: np.ndarray
    effect: np.ndarray
    trees: tuple
    ranker: Continuation | None = None
    matcher: Matcher | None = None

    @classmethod
    def load(cls, obj):
        return cls(
            **{k: np.asarray(v, float) for k, v in obj["adjustments"].items()},
            trees=tuple(Continuation(t) for t in obj["trees"]),
            ranker=Continuation(obj["ranker"]) if obj.get("ranker") else None,
            matcher=Matcher.load(obj["matcher"]) if obj.get("matcher") else None,
        )

    def prices(self, group, raw, strength):
        if not strength:
            return raw
        center = self.typical[group]
        adjustment = self.intercept[group] + self.slope[group] * (raw - center)
        return np.maximum(0.25 * raw, raw + strength * adjustment)

    def standardize(self, group, model, confidence, length):
        x = np.column_stack((confidence, length))
        return ((x - self.location[group, model]) / self.spread[group, model]).clip(-3, 3)

    def update(self, group, model, confidence, length):
        """Predict how a paid model's evidence shifts the remaining models' relative quality."""
        centered = self.standardize(group, model, confidence, length)
        return np.einsum("ij,ijk->ik", centered, self.effect[group, model])

    def keep(self, features, margin):
        values = np.stack([tree.predict(features) for tree in self.trees])
        return values.mean(0) >= margin
