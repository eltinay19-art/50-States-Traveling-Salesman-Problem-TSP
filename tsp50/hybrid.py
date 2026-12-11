"""Algorithm D - hybrid pipeline.

1. Nearest Neighbour from every state -> diverse, good initial solutions.
2. Genetic Algorithm seeded with those tours -> global exploration.
3. 2-opt + Or-opt + 3-opt descent on the best distinct GA individuals.
4. Exact DFJ MILP verification: proves (or disproves) optimality of the
   hybrid's tour and reports the true optimality gap.
"""
from __future__ import annotations

import time

from .core import EPS, SolverResult, canonical, rotate_to_start, tour_length
from .exact import solve_dfj_ortools
from .heuristics import local_search, nearest_neighbor
from .metaheuristics import genetic_algorithm


def hybrid(D, start=0, seed=0, generations=600, pop_size=300, polish_top=40,
           verify=True, verify_time_limit_s=600.0):
    n = D.shape[0]
    t0 = time.perf_counter()
    stages = {}

    # 1. Nearest-neighbour seeds from every possible start state.
    nn_tours = [nearest_neighbor(D, s) for s in range(n)]
    nn_lens = [tour_length(t, D) for t in nn_tours]
    stages["nn_best_km"] = min(nn_lens)
    stages["nn_time_s"] = time.perf_counter() - t0

    # 2. GA seeded with the NN tours (rest of the population random).
    t1 = time.perf_counter()
    ga_best, ga_len, gens, pop, _ = genetic_algorithm(
        D, seed=seed, pop_size=pop_size, generations=generations, seed_tours=nn_tours,
        stall_limit=200)
    stages["ga_best_km"] = ga_len
    stages["ga_generations"] = gens
    stages["ga_time_s"] = time.perf_counter() - t1

    # 3. Local search on the best distinct individuals.
    t2 = time.perf_counter()
    seen, cands = set(), []
    for ind in sorted(pop, key=lambda x: x.fitness.values[0]):
        key = tuple(canonical(ind, 0))
        if key not in seen:
            seen.add(key)
            cands.append(list(ind))
        if len(cands) >= polish_top:
            break
    best_t, best_l, ls_moves = None, float("inf"), 0
    for c in cands:
        t, counts = local_search(c, D)
        ls_moves += counts["2opt"] + counts["oropt"] + counts["3opt"]
        L = tour_length(t, D)
        if L < best_l - EPS:
            best_t, best_l = t, L
    stages["ls_best_km"] = best_l
    stages["ls_moves"] = ls_moves
    stages["ls_time_s"] = time.perf_counter() - t2
    heuristic_time = time.perf_counter() - t0
    best_t = rotate_to_start(best_t, start)

    res = SolverResult(
        "Hybrid: NN -> GA -> 2/3-opt -> exact verification", "Hybrid", best_t, best_l,
        heuristic_time, gens + ls_moves, "GA generations + local-search moves",
        status="heuristic (unverified)",
        notes=(f"NN best {stages['nn_best_km']:.1f} km; GA best {ga_len:.1f} km after "
               f"{gens} gens; LS best {best_l:.1f} km ({ls_moves} moves on "
               f"{len(cands)} tours)"))

    # 4. Exact verification.
    if verify:
        ex = solve_dfj_ortools(D, start=start, time_limit_s=verify_time_limit_s)
        stages["verify_time_s"] = ex.runtime_s
        res.runtime_s = time.perf_counter() - t0
        if ex.proven_optimal:
            gap = (best_l - ex.length_km) / ex.length_km
            res.lower_bound_km = ex.length_km
            if gap <= 1e-9:
                res.proven_optimal = True
                res.status = "OPTIMAL (verified by exact DFJ MILP)"
            else:
                # Preserve the best solution: adopt the certified optimum.
                res.notes += (f"; exact stage improved it to {ex.length_km:.1f} km "
                              f"(hybrid output replaced by certified optimum)")
                res.tour, res.length_km, res.proven_optimal = ex.tour, ex.length_km, True
                res.status = "OPTIMAL (after exact stage; heuristic stages were " \
                             f"{gap:.4%} above)"
        else:
            res.lower_bound_km = ex.lower_bound_km
            res.status = f"exact verification incomplete: {ex.status}"
        res.notes += f"; exact verification {ex.runtime_s:.1f}s, {ex.iterations} cut rounds"
    res.history = [(k, v) for k, v in stages.items()]
    return res
