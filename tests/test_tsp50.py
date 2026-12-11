"""Unit tests: run with  python -m pytest tests  (or  python tests/test_tsp50.py)."""
import itertools
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for _lib in (os.environ.get("TSP50_PYLIBS"), str(ROOT / "pylibs")):
    if _lib and Path(_lib).exists():
        sys.path.insert(0, _lib)
        break

import numpy as np  # noqa: E402

from tsp50.core import tour_length  # noqa: E402
from tsp50.data import load_dataset  # noqa: E402
from tsp50.distance import distance_matrix, haversine_km, km_to_miles  # noqa: E402
from tsp50.exact import solve_dfj_highs, solve_dfj_ortools  # noqa: E402
from tsp50.heuristics import local_search, nearest_neighbor, three_opt, two_opt  # noqa: E402
from tsp50.validation import RouteValidationError, validate_route  # noqa: E402


def _random_instance(n, seed):
    rng = np.random.default_rng(seed)
    lat = rng.uniform(25, 49, n)
    lon = rng.uniform(-124, -67, n)
    return distance_matrix(lat, lon)[0]


def _brute_force(D):
    n = D.shape[0]
    best = min(itertools.permutations(range(1, n)),
               key=lambda p: tour_length((0,) + p, D))
    return tour_length((0,) + best, D)


def test_haversine_known_value():
    # One degree of latitude along a meridian = R * pi / 180.
    assert abs(haversine_km(0, 0, 1, 0) - 6371.0088 * np.pi / 180) < 1e-9
    assert abs(km_to_miles(1.609344) - 1.0) < 1e-12


def test_datasets_load():
    for name in ("capitals", "centers"):
        df = load_dataset(name)
        assert len(df) == 50


def test_exact_matches_brute_force():
    for seed in range(3):
        D = _random_instance(8, seed)
        bf = _brute_force(D)
        for solver in (solve_dfj_ortools, solve_dfj_highs):
            r = solver(D, start=0, time_limit_s=60)
            assert r.proven_optimal
            assert abs(r.length_km - bf) < 1e-6


def test_local_search_never_worse_and_valid():
    D = _random_instance(30, 7)
    nn = nearest_neighbor(D, 0)
    for fn in (two_opt, three_opt):
        t, _ = fn(nn, D)
        assert tour_length(t, D) <= tour_length(nn, D) + 1e-9
        validate_route(t[t.index(0):] + t[:t.index(0)], D, 0)
    t, _ = local_search(nn, D)
    assert tour_length(t, D) <= tour_length(nn, D) + 1e-9


def test_validation_rejects_bad_routes():
    D = _random_instance(6, 1)
    for bad in ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 4], [1, 0, 2, 3, 4, 5]):
        try:
            validate_route(bad, D, 0)
        except RouteValidationError:
            continue
        raise AssertionError(f"accepted invalid route {bad}")
    try:
        validate_route([0, 1, 2, 3, 4, 5], D, 0, claimed_length_km=1.0)
    except RouteValidationError:
        pass
    else:
        raise AssertionError("accepted wrong claimed length")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
