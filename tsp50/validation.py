"""Automatic validation of a TSP route against every model constraint."""
from __future__ import annotations

import numpy as np


class RouteValidationError(AssertionError):
    pass


def validate_route(tour, D, start: int, claimed_length_km: float | None = None,
                   tol_km: float = 1e-6) -> dict:
    """Validate a tour given as a list of n state indices (the return leg to the
    start is implicit). Checks every requirement of the problem statement and
    the MILP constraints on the induced x(i,j) assignment matrix.
    Raises RouteValidationError if any check fails; returns the check dict."""
    n = D.shape[0]
    t = [int(x) for x in tour]
    route = t + [t[0]]  # explicit closed route
    c = {}
    c["n_states_expected"] = n
    c["n_positions_in_tour"] = len(t)
    c["tour_length_equals_n"] = len(t) == n
    if any(not 0 <= v < n for v in t):
        raise RouteValidationError("Route contains an unknown state index")
    c["all_states_included"] = set(t) == set(range(n))
    c["no_state_visited_twice"] = len(set(t)) == len(t)
    c["no_state_missing"] = len(set(range(n)) - set(t)) == 0
    c["starts_at_configured_start"] = t[0] == start
    c["start_equals_end"] = route[0] == route[-1]
    # Continuity: each consecutive pair is a valid finite edge.
    legs = [(route[k], route[k + 1]) for k in range(len(t))]
    c["route_continuous"] = all(a != b and np.isfinite(D[a, b]) for a, b in legs)

    # Constraint check on the induced directed assignment x(i,j).
    x = np.zeros((n, n), dtype=int)
    for a, b in legs:
        x[a, b] += 1
    c["out_degree_exactly_1"] = bool(np.all(x.sum(axis=1) == 1))
    c["in_degree_exactly_1"] = bool(np.all(x.sum(axis=0) == 1))
    c["no_self_loops"] = bool(np.all(np.diag(x) == 0))
    # Subtour elimination: following successors from start must visit all n.
    succ = {a: b for a, b in legs}
    seen, cur = [], start
    for _ in range(n):
        seen.append(cur)
        cur = succ.get(cur, -1)
    c["single_cycle_no_subtours"] = cur == start and len(set(seen)) == n

    recomputed = float(sum(D[a, b] for a, b in legs))
    c["recomputed_length_km"] = recomputed
    if claimed_length_km is not None:
        c["claimed_length_km"] = float(claimed_length_km)
        c["length_matches_claim"] = abs(recomputed - claimed_length_km) <= tol_km
    failed = [k for k, v in c.items() if isinstance(v, bool) and not v]
    c["passed"] = not failed
    if failed:
        raise RouteValidationError(f"Route validation failed: {failed}")
    return c
