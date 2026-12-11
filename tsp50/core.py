"""Shared types and tour utilities."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

EPS = 1e-9


@dataclass
class SolverResult:
    algorithm: str
    family: str  # Exact / Heuristic / Metaheuristic / Hybrid
    tour: list[int] | None
    length_km: float | None
    runtime_s: float
    iterations: int
    iteration_unit: str
    lower_bound_km: float | None = None
    proven_optimal: bool = False
    status: str = ""
    model_size: str = ""
    notes: str = ""
    runs: list[float] = field(default_factory=list)  # lengths of repeated runs
    history: list[tuple[float, float]] = field(default_factory=list)  # (t, best)


def tour_length(tour, D) -> float:
    t = np.asarray(tour)
    return float(D[t, np.roll(t, -1)].sum())


def rotate_to_start(tour, start: int) -> list[int]:
    t = list(int(x) for x in tour)
    k = t.index(start)
    return t[k:] + t[:k]


def canonical(tour, start: int) -> list[int]:
    """Rotate to start and pick the direction whose 2nd city has the lower index
    (a symmetric tour and its reverse are the same cycle)."""
    t = rotate_to_start(tour, start)
    if len(t) > 2 and t[-1] < t[1]:
        t = [t[0]] + t[1:][::-1]
    return t


def same_cycle(a, b) -> bool:
    if len(a) != len(b):
        return False
    s = a[0]
    return canonical(a, s) == canonical(b, s)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0

    def now(self):
        return time.perf_counter() - self.t0
