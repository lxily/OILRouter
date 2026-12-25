"""Seed-local training rows and macro task weights."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Training:
    x: np.ndarray
    task: np.ndarray
    y: np.ndarray
    cost: np.ndarray
    available: np.ndarray
    ref: int

    def take(self, rows):
        return Training(
            self.x[rows],
            self.task[rows],
            self.y[rows],
            self.cost[rows],
            self.available[rows],
            self.ref,
        )


def task_weights(tasks):
    _, labels, counts = np.unique(tasks, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[labels])


def reference(available, ref):
    if not available.any(axis=1).all():
        raise ValueError("Question without any eligible model")
    return np.where(available[:, ref], ref, available.argmax(axis=1))
