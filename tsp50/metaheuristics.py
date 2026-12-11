"""Algorithm C - metaheuristics.

Each algorithm is a *pure* metaheuristic (started from random permutations,
no local-search post-processing) so that the comparison isolates its own
search behaviour. Every algorithm is seeded for reproducibility.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
from deap import base, creator, tools

from .core import EPS, tour_length

# --------------------------------------------------------------------------- #
# Genetic algorithm (DEAP)
# --------------------------------------------------------------------------- #
if not hasattr(creator, "FitnessMinTSP"):
    creator.create("FitnessMinTSP", base.Fitness, weights=(-1.0,))
    creator.create("TourInd", list, fitness=creator.FitnessMinTSP)


def _mut_inversion(ind, rng: random.Random):
    i, j = sorted(rng.sample(range(len(ind)), 2))
    ind[i:j + 1] = ind[i:j + 1][::-1]
    return (ind,)


def genetic_algorithm(D, seed=0, pop_size=300, generations=1000, cxpb=0.85,
                      mutpb=0.35, tournsize=3, elite=4, seed_tours=None,
                      stall_limit=None):
    """Steady elitist GA: ordered crossover (OX1), inversion + swap mutation,
    tournament selection. Returns (best_tour, best_len, generations_run,
    final_population, history)."""
    n = D.shape[0]
    rng = random.Random(seed)
    random.seed(seed)  # DEAP operators use the global RNG
    Dl = D.tolist()

    def evaluate(ind):
        s = Dl[ind[-1]][ind[0]]
        for a, b in zip(ind, ind[1:]):
            s += Dl[a][b]
        return (s,)

    tb = base.Toolbox()
    tb.register("mate", tools.cxOrdered)
    tb.register("select", tools.selTournament, tournsize=tournsize)

    pop = []
    for t in (seed_tours or [])[:pop_size]:
        pop.append(creator.TourInd(list(t)))
    while len(pop) < pop_size:
        perm = list(range(n))
        rng.shuffle(perm)
        pop.append(creator.TourInd(perm))
    for ind in pop:
        ind.fitness.values = evaluate(ind)

    hof = tools.HallOfFame(1)
    hof.update(pop)
    history = [(0, hof[0].fitness.values[0])]
    stall, g = 0, 0
    for g in range(1, generations + 1):
        elites = [creator.TourInd(e) for e in tools.selBest(pop, elite)]
        for e, src in zip(elites, tools.selBest(pop, elite)):
            e.fitness.values = src.fitness.values
        off = [creator.TourInd(x) for x in tb.select(pop, len(pop) - elite)]
        for c1, c2 in zip(off[::2], off[1::2]):
            if rng.random() < cxpb:
                tb.mate(c1, c2)
        for m in off:
            if rng.random() < mutpb:
                _mut_inversion(m, rng)
            if rng.random() < 0.1:
                i, j = rng.sample(range(n), 2)
                m[i], m[j] = m[j], m[i]
            m.fitness.values = evaluate(m)
        pop = elites + off
        prev = hof[0].fitness.values[0]
        hof.update(pop)
        best = hof[0].fitness.values[0]
        if best < prev - EPS:
            history.append((g, best))
            stall = 0
        else:
            stall += 1
        if stall_limit and stall >= stall_limit:
            break
    return list(hof[0]), hof[0].fitness.values[0], g, pop, history


# --------------------------------------------------------------------------- #
# Simulated annealing (2-opt + or-move neighbourhood)
# --------------------------------------------------------------------------- #
def simulated_annealing(D, seed=0, n_iter=1_500_000, accept0=0.5, t_end_ratio=1e-4):
    n = D.shape[0]
    rng = random.Random(seed)
    Dl = D.tolist()
    t = list(range(n))
    rng.shuffle(t)
    cur = tour_length(t, D)

    def delta2(t, i, j):  # reverse t[i+1..j], i<j
        a, b, c, d = t[i], t[i + 1], t[j], t[(j + 1) % n]
        return Dl[a][c] + Dl[b][d] - Dl[a][b] - Dl[c][d]

    # Initial temperature from sampled uphill moves.
    ups = []
    for _ in range(2000):
        i, j = sorted(rng.sample(range(n), 2))
        if j - i >= 2 and not (i == 0 and j == n - 1):
            dd = delta2(t, i, j)
            if dd > 0:
                ups.append(dd)
    T0 = -np.mean(ups) / math.log(accept0)
    T = T0
    alpha = t_end_ratio ** (1.0 / n_iter)
    best, best_t = cur, t[:]
    accepted = 0
    for _ in range(n_iter):
        i = rng.randrange(n - 2)
        j = rng.randrange(i + 2, n)
        if i == 0 and j == n - 1:  # adjacent edges: not a valid 2-opt move
            T *= alpha
            continue
        dd = delta2(t, i, j)
        if dd < 0 or rng.random() < math.exp(-dd / T):
            t[i + 1:j + 1] = t[i + 1:j + 1][::-1]
            cur += dd
            accepted += 1
            if cur < best - EPS:
                best, best_t = cur, t[:]
        T *= alpha
    return best_t, tour_length(best_t, D), n_iter, {"T0": T0, "accepted": accepted}


# --------------------------------------------------------------------------- #
# Tabu search (full 2-opt neighbourhood, edge-attribute tabu list)
# --------------------------------------------------------------------------- #
def tabu_search(D, seed=0, n_iter=4000, tenure=None):
    n = D.shape[0]
    rng = np.random.default_rng(seed)
    tenure = tenure or max(7, n // 4)
    t = rng.permutation(n)
    cur = tour_length(t, D)
    best, best_t = cur, t.copy()
    tabu = np.zeros((n, n), dtype=np.int64)  # iteration until which an edge may not be re-added
    I, J = np.triu_indices(n, 2)
    keep = ~((I == 0) & (J == n - 1))
    I, J = I[keep], J[keep]
    for it in range(1, n_iter + 1):
        A, B = t, np.roll(t, -1)
        ai, bi, aj, bj = A[I], B[I], A[J], B[J]
        delta = D[ai, aj] + D[bi, bj] - D[ai, bi] - D[aj, bj]
        is_tabu = (tabu[ai, aj] > it) | (tabu[bi, bj] > it)
        aspire = cur + delta < best - EPS
        allowed = ~is_tabu | aspire
        if not allowed.any():
            continue
        cand = np.where(allowed, delta, np.inf)
        k = int(np.argmin(cand))
        i, j = I[k], J[k]
        # Removed edges become tabu (may not be re-added) for `tenure` iterations.
        ten = tenure + int(rng.integers(0, 5))
        tabu[ai[k], bi[k]] = tabu[bi[k], ai[k]] = it + ten
        tabu[aj[k], bj[k]] = tabu[bj[k], aj[k]] = it + ten
        t = t.copy()
        t[i + 1:j + 1] = t[i + 1:j + 1][::-1]
        cur += delta[k]
        if cur < best - EPS:
            best, best_t = cur, t.copy()
    return [int(v) for v in best_t], tour_length(best_t, D), n_iter, {"tenure": tenure}


# --------------------------------------------------------------------------- #
# Ant colony optimisation (MAX-MIN Ant System)
# --------------------------------------------------------------------------- #
def ant_colony(D, seed=0, n_iter=400, n_ants=None, alpha=1.0, beta=3.0, rho=0.02,
               p_best=0.05):
    n = D.shape[0]
    rng = np.random.default_rng(seed)
    m = n_ants or n
    eta = 1.0 / np.where(D > 0, D, np.inf)
    # Initial pheromone from a nearest-neighbour tour length (MMAS convention).
    from .heuristics import nearest_neighbor
    L_nn = tour_length(nearest_neighbor(D, 0), D)
    tau_max = 1.0 / (rho * L_nn)
    tau = np.full((n, n), tau_max)
    best_len, best_t = np.inf, None
    rows = np.arange(m)
    for it in range(n_iter):
        W = (tau ** alpha) * (eta ** beta)
        tours = np.empty((m, n), dtype=np.int64)
        cur = rng.integers(0, n, size=m)
        tours[:, 0] = cur
        unvisited = np.ones((m, n), dtype=bool)
        unvisited[rows, cur] = False
        for s in range(1, n):
            P = W[cur] * unvisited
            cum = np.cumsum(P, axis=1)
            r = rng.random(m) * cum[:, -1]
            nxt = np.minimum((cum < r[:, None]).sum(axis=1), n - 1)
            # Guard against picking a visited city on floating-point edge cases.
            bad = ~unvisited[rows, nxt]
            if bad.any():
                nxt[bad] = np.argmax(unvisited[bad], axis=1)
            tours[:, s] = nxt
            unvisited[rows, nxt] = False
            cur = nxt
        lens = D[tours, np.roll(tours, -1, axis=1)].sum(axis=1)
        ib = int(np.argmin(lens))
        if lens[ib] < best_len - EPS:
            best_len, best_t = float(lens[ib]), tours[ib].copy()
        # MMAS update: evaporate, deposit with iteration-best (or global-best), clamp.
        tau *= (1 - rho)
        dep_t, dep_l = (tours[ib], lens[ib]) if it % 5 else (best_t, best_len)
        a, b = dep_t, np.roll(dep_t, -1)
        tau[a, b] += 1.0 / dep_l
        tau[b, a] += 1.0 / dep_l
        tau_max = 1.0 / (rho * best_len)
        pr = p_best ** (1.0 / n)
        tau_min = tau_max * (1 - pr) / ((n / 2 - 1) * pr)
        np.clip(tau, tau_min, tau_max, out=tau)
    return [int(v) for v in best_t], tour_length(best_t, D), n_iter, {"ants": m}


# --------------------------------------------------------------------------- #
# OR-Tools routing solver with Guided Local Search
# --------------------------------------------------------------------------- #
def ortools_gls(D, start=0, time_limit_s=30):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n = D.shape[0]
    Dm = np.rint(D * 1000).astype(np.int64).tolist()  # metres
    manager = pywrapcp.RoutingIndexManager(n, 1, start)
    routing = pywrapcp.RoutingModel(manager)

    def cost(i, j):
        return Dm[manager.IndexToNode(i)][manager.IndexToNode(j)]

    cb = routing.RegisterTransitCallback(cost)
    routing.SetArcCostEvaluatorOfAllVehicles(cb)
    counter = {"solutions": 0}
    routing.AddAtSolutionCallback(lambda: counter.__setitem__("solutions",
                                                               counter["solutions"] + 1))
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
    p.time_limit.seconds = int(time_limit_s)
    t0 = time.perf_counter()
    sol = routing.SolveWithParameters(p)
    elapsed = time.perf_counter() - t0
    idx, tour = routing.Start(0), []
    while not routing.IsEnd(idx):
        tour.append(manager.IndexToNode(idx))
        idx = sol.Value(routing.NextVar(idx))
    return tour, tour_length(tour, D), counter["solutions"], elapsed
