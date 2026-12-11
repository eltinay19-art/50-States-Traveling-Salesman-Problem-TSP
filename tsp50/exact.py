"""Algorithm A - exact optimization.

* solve_dfj_ortools : symmetric TSP, Dantzig-Fulkerson-Johnson (DFJ) subtour
  elimination added lazily in a cutting-plane loop; every master problem is a
  MILP solved to proven optimality by SCIP (branch and bound) through Google
  OR-Tools. When the master's optimum is a single Hamiltonian cycle, that cycle
  is a proven global optimum (it is optimal for a relaxation and feasible for
  the full problem).
* solve_dfj_highs   : the same algorithm on an independent solver stack
  (SciPy + HiGHS), used as a second, independent certificate.
* subtour_lp_bound  : LP relaxation with exact separation of fractional
  subtour cuts (connected components + Stoer-Wagner global min cut). Gives the
  Held-Karp / subtour-LP lower bound used to quantify optimality gaps.
* solve_mtz_ortools : asymmetric Miller-Tucker-Zemlin (MTZ) formulation,
  solved by SCIP with a time limit (weaker LP relaxation; reported honestly).
* solve_cpsat_circuit : OR-Tools CP-SAT with the global AddCircuit constraint
  on distances rounded to whole metres.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .core import SolverResult, tour_length

INT_TOL = 0.5


def _components(n, edges):
    """Connected components (union-find) of the graph induced by chosen edges."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    groups = {}
    for v in range(n):
        groups.setdefault(find(v), []).append(v)
    return sorted(groups.values())


def stoer_wagner(W: np.ndarray):
    """Global minimum cut of an undirected weighted graph (dense weight matrix).
    Returns (cut_value, one_side_as_set). O(n^3); n = 50 here."""
    n = W.shape[0]
    W = W.astype(float).copy()
    groups = [{v} for v in range(n)]
    active = list(range(n))
    best_val, best_set = np.inf, None
    while len(active) > 1:
        idx = np.array(active)
        w = np.zeros(n)
        added = np.zeros(n, dtype=bool)
        prev = last = None
        for _ in range(len(active)):
            cand = np.where(added[idx], -np.inf, w[idx])
            sel = int(idx[int(np.argmax(cand))])
            added[sel] = True
            prev, last = last, sel
            w += W[sel]
        cut = w[last] - W[last, last]
        if cut < best_val:
            best_val, best_set = cut, set(groups[last])
        # merge `last` into `prev`
        groups[prev] |= groups[last]
        W[prev] += W[last]
        W[:, prev] += W[:, last]
        W[prev, prev] = 0.0
        W[last] = 0.0
        W[:, last] = 0.0
        active.remove(last)
    return float(best_val), best_set


def _tour_from_edges(n, edges, start):
    adj = {i: [] for i in range(n)}
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    tour, prev, cur = [start], None, start
    for _ in range(n - 1):
        nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
        tour.append(nxt)
        prev, cur = cur, nxt
    return tour


def _edge_list(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


# --------------------------------------------------------------------------- #
# DFJ cutting plane with OR-Tools / SCIP
# --------------------------------------------------------------------------- #
def solve_dfj_ortools(D, start=0, time_limit_s=600.0, backend="SCIP") -> SolverResult:
    from ortools.linear_solver import pywraplp

    n = D.shape[0]
    t0 = time.perf_counter()
    solver = pywraplp.Solver.CreateSolver(backend)
    if solver is None:
        raise RuntimeError(f"OR-Tools backend {backend} unavailable")
    E = _edge_list(n)
    x = {e: solver.BoolVar(f"x_{e[0]}_{e[1]}") for e in E}
    for v in range(n):
        solver.Add(sum(x[e] for e in E if v in e) == 2)
    solver.Minimize(sum(float(D[i, j]) * x[(i, j)] for i, j in E))
    params = pywraplp.MPSolverParameters()
    params.SetDoubleParam(params.RELATIVE_MIP_GAP, 0.0)

    rounds, cuts, lb, history = 0, 0, None, []
    status_txt = "time limit"
    while True:
        remaining = time_limit_s - (time.perf_counter() - t0)
        if remaining <= 0:
            break
        solver.SetTimeLimit(int(remaining * 1000))
        status = solver.Solve(params)
        rounds += 1
        if status != pywraplp.Solver.OPTIMAL:
            status_txt = f"master MILP not optimal (status {status})"
            break
        lb = solver.Objective().Value()
        chosen = [e for e in E if x[e].solution_value() > INT_TOL]
        comps = _components(n, chosen)
        history.append((time.perf_counter() - t0, lb))
        if len(comps) == 1:
            tour = _tour_from_edges(n, chosen, start)
            L = tour_length(tour, D)
            return SolverResult(
                "Exact: DFJ cutting-plane MILP (OR-Tools + SCIP)", "Exact", tour, L,
                time.perf_counter() - t0, rounds, "cut rounds (MILP solves)",
                lower_bound_km=lb, proven_optimal=True,
                status="OPTIMAL (single tour at master-MILP optimum, gap 0)",
                model_size=f"{len(E)} binary vars, {n} degree rows + {cuts} SEC cuts",
                notes=f"{cuts} subtour-elimination cuts added lazily; solver objective "
                      f"{lb:.6f} vs recomputed {L:.6f} km", history=history)
        for S in comps:
            Sset = set(S)
            solver.Add(sum(x[e] for e in E if e[0] in Sset and e[1] in Sset) <= len(S) - 1)
            cuts += 1
    return SolverResult(
        "Exact: DFJ cutting-plane MILP (OR-Tools + SCIP)", "Exact", None, None,
        time.perf_counter() - t0, rounds, "cut rounds (MILP solves)", lower_bound_km=lb,
        status=status_txt, model_size=f"{len(E)} binary vars, {cuts} SEC cuts",
        history=history)


# --------------------------------------------------------------------------- #
# DFJ cutting plane with SciPy / HiGHS (independent certificate)
# --------------------------------------------------------------------------- #
def solve_dfj_highs(D, start=0, time_limit_s=600.0) -> SolverResult:
    n = D.shape[0]
    t0 = time.perf_counter()
    E = _edge_list(n)
    m = len(E)
    c = np.array([D[i, j] for i, j in E])
    rows, cols = [], []
    for k, (i, j) in enumerate(E):
        rows += [i, j]
        cols += [k, k]
    A_deg = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, m))
    sec_rows, sec_rhs = [], []
    rounds, lb, history = 0, None, []
    status_txt = "time limit"
    while True:
        remaining = time_limit_s - (time.perf_counter() - t0)
        if remaining <= 0:
            break
        cons = [LinearConstraint(A_deg, 2, 2)]
        if sec_rows:
            A_sec = sparse.vstack(sec_rows).tocsr()
            cons.append(LinearConstraint(A_sec, -np.inf, np.array(sec_rhs, dtype=float)))
        res = milp(c, constraints=cons, integrality=np.ones(m), bounds=Bounds(0, 1),
                   options={"mip_rel_gap": 0.0, "time_limit": remaining, "disp": False})
        rounds += 1
        if res.status != 0:
            status_txt = f"HiGHS status {res.status}: {res.message}"
            break
        lb = float(res.fun)
        chosen = [E[k] for k in np.flatnonzero(res.x > INT_TOL)]
        comps = _components(n, chosen)
        history.append((time.perf_counter() - t0, lb))
        if len(comps) == 1:
            tour = _tour_from_edges(n, chosen, start)
            L = tour_length(tour, D)
            return SolverResult(
                "Exact: DFJ cutting-plane MILP (SciPy + HiGHS)", "Exact", tour, L,
                time.perf_counter() - t0, rounds, "cut rounds (MILP solves)",
                lower_bound_km=lb, proven_optimal=True,
                status="OPTIMAL (single tour at master-MILP optimum, gap 0)",
                model_size=f"{m} binary vars, {n} degree rows + {len(sec_rows)} SEC cuts",
                notes="Independent solver stack used as a second optimality certificate",
                history=history)
        for S in comps:
            Sset = set(S)
            idx = [k for k, (i, j) in enumerate(E) if i in Sset and j in Sset]
            sec_rows.append(sparse.csr_matrix((np.ones(len(idx)), ([0] * len(idx), idx)),
                                              shape=(1, m)))
            sec_rhs.append(len(S) - 1)
    return SolverResult(
        "Exact: DFJ cutting-plane MILP (SciPy + HiGHS)", "Exact", None, None,
        time.perf_counter() - t0, rounds, "cut rounds (MILP solves)", lower_bound_km=lb,
        status=status_txt, history=history)


# --------------------------------------------------------------------------- #
# Subtour LP (Held-Karp) bound with fractional cut separation
# --------------------------------------------------------------------------- #
def subtour_lp_bound(D, max_rounds=500) -> dict:
    n = D.shape[0]
    t0 = time.perf_counter()
    E = _edge_list(n)
    m = len(E)
    c = np.array([D[i, j] for i, j in E])
    rows, cols = [], []
    for k, (i, j) in enumerate(E):
        rows += [i, j]
        cols += [k, k]
    A_eq = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, m))
    b_eq = np.full(n, 2.0)
    A_ub, b_ub = [], []
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        res = linprog(c, A_ub=sparse.vstack(A_ub).tocsr() if A_ub else None,
                      b_ub=np.array(b_ub) if b_ub else None, A_eq=A_eq, b_eq=b_eq,
                      bounds=(0, 1), method="highs")
        if res.status != 0:
            raise RuntimeError(f"LP failed: {res.message}")
        xv = res.x
        support = [E[k] for k in np.flatnonzero(xv > 1e-9)]
        comps = _components(n, support)
        new_sets = []
        if len(comps) > 1:
            new_sets = [set(s) for s in comps]
        else:
            W = np.zeros((n, n))
            for k in np.flatnonzero(xv > 1e-9):
                i, j = E[k]
                W[i, j] = W[j, i] = xv[k]
            cut_value, S = stoer_wagner(W)
            if cut_value < 2.0 - 1e-6:
                new_sets = [S if len(S) <= n // 2 else set(range(n)) - S]
        if not new_sets:
            integral = bool(np.all((xv < 1e-6) | (xv > 1 - 1e-6)))
            return {"lower_bound_km": float(res.fun), "rounds": rounds,
                    "cuts": len(A_ub), "integral": integral,
                    "runtime_s": time.perf_counter() - t0,
                    "fractional_edges": int(np.sum((xv > 1e-6) & (xv < 1 - 1e-6)))}
        for S in new_sets:
            idx = [k for k, (i, j) in enumerate(E) if i in S and j in S]
            A_ub.append(sparse.csr_matrix((np.ones(len(idx)), ([0] * len(idx), idx)),
                                          shape=(1, m)))
            b_ub.append(len(S) - 1)
    raise RuntimeError("Subtour LP did not converge")


# --------------------------------------------------------------------------- #
# MTZ formulation (SCIP)
# --------------------------------------------------------------------------- #
def solve_mtz_ortools(D, start=0, time_limit_s=120.0, hint_tour=None) -> SolverResult:
    from ortools.linear_solver import pywraplp

    n = D.shape[0]
    t0 = time.perf_counter()
    solver = pywraplp.Solver.CreateSolver("SCIP")
    x = {(i, j): solver.BoolVar(f"x_{i}_{j}") for i in range(n) for j in range(n) if i != j}
    u = {i: solver.NumVar(1, n - 1, f"u_{i}") for i in range(n) if i != start}
    for i in range(n):
        solver.Add(sum(x[i, j] for j in range(n) if j != i) == 1)  # one outgoing
        solver.Add(sum(x[j, i] for j in range(n) if j != i) == 1)  # one incoming
    for i in u:
        for j in u:
            if i != j:
                solver.Add(u[i] - u[j] + (n - 1) * x[i, j] <= n - 2)
    solver.Minimize(sum(float(D[i, j]) * v for (i, j), v in x.items()))
    if hint_tour is not None:
        arcs = set(zip(hint_tour, hint_tour[1:] + hint_tour[:1]))
        solver.SetHint(list(x.values()), [1.0 if k in arcs else 0.0 for k in x])
    solver.SetTimeLimit(int(time_limit_s * 1000))
    params = pywraplp.MPSolverParameters()
    params.SetDoubleParam(params.RELATIVE_MIP_GAP, 0.0)
    status = solver.Solve(params)
    elapsed = time.perf_counter() - t0
    size = (f"{len(x)} binary + {len(u)} continuous vars, "
            f"{solver.NumConstraints()} constraints")
    bound = solver.Objective().BestBound()
    if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        succ = {i: j for (i, j), v in x.items() if v.solution_value() > INT_TOL}
        tour, cur = [start], start
        for _ in range(n - 1):
            cur = succ[cur]
            tour.append(cur)
        L = tour_length(tour, D)
        opt = status == pywraplp.Solver.OPTIMAL
        return SolverResult(
            "Exact: MTZ MILP (OR-Tools + SCIP)", "Exact", tour, L, elapsed,
            int(solver.nodes()), "branch-and-bound nodes", lower_bound_km=bound,
            proven_optimal=opt,
            status="OPTIMAL" if opt else f"FEASIBLE - time limit {time_limit_s:.0f}s hit",
            model_size=size, notes="cold start" if hint_tour is None else "warm start hint")
    return SolverResult("Exact: MTZ MILP (OR-Tools + SCIP)", "Exact", None, None, elapsed,
                        int(solver.nodes()), "branch-and-bound nodes", lower_bound_km=bound,
                        status=f"no solution (status {status})", model_size=size)


# --------------------------------------------------------------------------- #
# CP-SAT circuit model
# --------------------------------------------------------------------------- #
def solve_cpsat_circuit(D, start=0, time_limit_s=120.0, workers=8, seed=0) -> SolverResult:
    from ortools.sat.python import cp_model

    n = D.shape[0]
    t0 = time.perf_counter()
    Dm = np.rint(D * 1000).astype(np.int64)  # metres
    model = cp_model.CpModel()
    arcs, lits = [], {}
    for i in range(n):
        for j in range(n):
            if i != j:
                lit = model.NewBoolVar(f"a_{i}_{j}")
                lits[i, j] = lit
                arcs.append((i, j, lit))
    model.AddCircuit(arcs)
    model.Minimize(sum(int(Dm[i, j]) * lit for (i, j), lit in lits.items()))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit_s
    s.parameters.num_workers = workers
    s.parameters.random_seed = seed
    status = s.Solve(model)
    elapsed = time.perf_counter() - t0
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        succ = {i: j for (i, j), lit in lits.items() if s.Value(lit)}
        tour, cur = [start], start
        for _ in range(n - 1):
            cur = succ[cur]
            tour.append(cur)
        L = tour_length(tour, D)
        opt = status == cp_model.OPTIMAL
        return SolverResult(
            "Exact: CP-SAT AddCircuit (OR-Tools)", "Exact", tour, L, elapsed,
            int(s.NumBranches()), "search branches",
            lower_bound_km=s.BestObjectiveBound() / 1000.0,
            proven_optimal=False,  # certificate is w.r.t. metre-rounded distances
            status=("OPTIMAL on metre-rounded matrix" if opt
                    else f"FEASIBLE - time limit {time_limit_s:.0f}s hit"),
            model_size=f"{len(lits)} arc literals, 1 circuit constraint",
            notes="Objective uses distances rounded to 1 m; bound is converted back to km")
    return SolverResult("Exact: CP-SAT AddCircuit (OR-Tools)", "Exact", None, None, elapsed,
                        int(s.NumBranches()), "search branches",
                        status=f"no solution ({s.StatusName(status)})")
