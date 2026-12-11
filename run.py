"""Run the full 50-state TSP study.

Example:
    python run.py --dataset capitals --start AL --seed 42
    python run.py --dataset centers --start KS --units km
    python run.py --quick            # shorter metaheuristic budgets for a smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Optional dependency folder (pip install --target <dir>); see README.
for _lib in (os.environ.get("TSP50_PYLIBS"), str(ROOT / "pylibs")):
    if _lib and Path(_lib).exists():
        sys.path.insert(0, _lib)
        break

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tsp50 import __version__  # noqa: E402
from tsp50.core import SolverResult, Timer, rotate_to_start, same_cycle, tour_length  # noqa: E402
from tsp50.data import load_dataset, resolve_start  # noqa: E402
from tsp50.distance import (KM_PER_MILE, distance_matrix, km_to_miles,  # noqa: E402
                            validate_distance_matrix)
from tsp50.exact import (solve_cpsat_circuit, solve_dfj_highs, solve_dfj_ortools,  # noqa: E402
                         solve_mtz_ortools, subtour_lp_bound)
from tsp50.heuristics import local_search, nearest_neighbor, or_opt, three_opt, two_opt  # noqa: E402
from tsp50.hybrid import hybrid  # noqa: E402
from tsp50.metaheuristics import (ant_colony, genetic_algorithm, ortools_gls,  # noqa: E402
                                  simulated_annealing, tabu_search)
from tsp50.report import write_report  # noqa: E402
from tsp50.validation import validate_route  # noqa: E402
from tsp50.visualize import comparison_png, route_map_html, route_map_png  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def repeated(name, family, fn, seeds, D, start, unit):
    """Run a stochastic algorithm once per seed; keep the best tour, record all."""
    runs, best = [], None
    total, iters = 0.0, 0
    for s in seeds:
        with Timer() as tm:
            tour, L, it, info = fn(D, s)
        total += tm.elapsed
        iters += it
        runs.append(L)
        if best is None or L < best[1]:
            best = (tour, L, s, info)
    tour = rotate_to_start(best[0], start)
    notes = (f"{len(seeds)} seeded runs; best seed {best[2]}; mean "
             f"{statistics.mean(runs):.1f} km, std "
             f"{statistics.pstdev(runs):.1f} km, worst {max(runs):.1f} km")
    return SolverResult(name, family, tour, tour_length(tour, D), total, iters, unit,
                        status="heuristic (no optimality guarantee)", notes=notes, runs=runs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="capitals",
                    help="'capitals', 'centers', or a path to a CSV (code,state,place,lat,lon)")
    ap.add_argument("--start", default="AL", help="Start state: postal code or name")
    ap.add_argument("--seed", type=int, default=42, help="Base random seed")
    ap.add_argument("--units", choices=["mi", "km"], default="mi", help="Display units")
    ap.add_argument("--out", default="outputs", help="Output directory root")
    ap.add_argument("--repeats", type=int, default=5, help="Seeded runs per metaheuristic")
    ap.add_argument("--exact-time", type=float, default=600, help="DFJ time limit (s)")
    ap.add_argument("--mtz-time", type=float, default=120, help="MTZ time limit (s)")
    ap.add_argument("--cpsat-time", type=float, default=120, help="CP-SAT time limit (s)")
    ap.add_argument("--gls-time", type=float, default=30, help="OR-Tools GLS time limit (s)")
    ap.add_argument("--quick", action="store_true", help="Smaller budgets (smoke test)")
    args = ap.parse_args(argv)

    q = args.quick
    seeds = [args.seed + k for k in range(2 if q else args.repeats)]
    df = load_dataset(args.dataset)
    ds_name = Path(args.dataset).stem if args.dataset not in ("capitals", "centers") else args.dataset
    start = resolve_start(df, args.start)
    out = ROOT / args.out / ds_name
    out.mkdir(parents=True, exist_ok=True)
    log(f"Dataset '{ds_name}': {len(df)} states, start = {df.state[start]}")

    # ---------------- Distance model -----------------------------------------
    D, raw_asym = distance_matrix(df.lat.values, df.lon.values)
    dchecks = validate_distance_matrix(D, df.lat.values, df.lon.values, raw_asym)
    log(f"Distance matrix validated: {dchecks['passed']} "
        f"(min {dchecks['min_km']:.1f} km, max {dchecks['max_km']:.1f} km)")
    codes = list(df.code)
    pd.DataFrame(D, index=codes, columns=codes).round(3).to_csv(out / "distance_matrix_km.csv")
    pd.DataFrame(km_to_miles(D), index=codes, columns=codes).round(3).to_csv(
        out / "distance_matrix_mi.csv")

    results: list[SolverResult] = []

    def add(r: SolverResult):
        if r.tour is not None:
            r.tour = rotate_to_start(r.tour, start)
            r.length_km = tour_length(r.tour, D)
        results.append(r)
        L = f"{r.length_km:,.3f} km" if r.length_km is not None else "no tour"
        log(f"  {r.algorithm}: {L} in {r.runtime_s:.2f}s [{r.status}]")
        return r

    # ---------------- Algorithm B: heuristics -------------------------------
    log("Algorithm B - heuristics")
    with Timer() as tm:
        nn = nearest_neighbor(D, start)
    initial = add(SolverResult("Heuristic: Nearest Neighbour (from start)", "Heuristic", nn,
                               tour_length(nn, D), tm.elapsed, len(nn) - 1, "greedy steps",
                               status="construction heuristic"))
    with Timer() as tm:
        nn_all = [nearest_neighbor(D, s) for s in range(len(df))]
        best_nn = min(nn_all, key=lambda t: tour_length(t, D))
    add(SolverResult("Heuristic: Nearest Neighbour (best of 50 starts)", "Heuristic", best_nn,
                     tour_length(best_nn, D), tm.elapsed, 50 * 49, "greedy steps",
                     status="construction heuristic"))
    with Timer() as tm:
        t2, m2 = two_opt(nn, D)
    add(SolverResult("Heuristic: NN + 2-opt", "Heuristic", t2, tour_length(t2, D), tm.elapsed,
                     m2, "improving moves", status="2-optimal local optimum"))
    with Timer() as tm:
        t3, m3 = three_opt(nn, D)
    add(SolverResult("Heuristic: NN + 3-opt", "Heuristic", t3, tour_length(t3, D), tm.elapsed,
                     m3, "improving moves", status="3-optimal local optimum"))
    with Timer() as tm:
        tv, cnt = local_search(nn, D)
    add(SolverResult("Heuristic: NN + 2-opt + Or-opt + 3-opt (VND)", "Heuristic", tv,
                     tour_length(tv, D), tm.elapsed, cnt["2opt"] + cnt["oropt"] + cnt["3opt"],
                     "improving moves", status="local optimum for all three neighbourhoods",
                     notes=f"moves: {cnt}"))
    # Multi-start: VND from 50 NN starts + random restarts (do not stop at one local optimum).
    with Timer() as tm:
        rng = np.random.default_rng(args.seed)
        starts = nn_all + [list(rng.permutation(len(df))) for _ in range(10 if q else 50)]
        ms_best, ms_moves, ms_lens = None, 0, []
        for s0 in starts:
            t_, c_ = local_search(s0, D)
            ms_moves += c_["2opt"] + c_["oropt"] + c_["3opt"]
            L_ = tour_length(t_, D)
            ms_lens.append(L_)
            if ms_best is None or L_ < tour_length(ms_best, D):
                ms_best = t_
    add(SolverResult("Heuristic: Multi-start VND (50 NN + random starts)", "Heuristic", ms_best,
                     tour_length(ms_best, D), tm.elapsed, ms_moves, "improving moves",
                     status="best of many local optima",
                     notes=f"{len(starts)} starts; {sum(abs(x - min(ms_lens)) < 1e-6 for x in ms_lens)}"
                           f" reached the best length; worst {max(ms_lens):.1f} km",
                     runs=ms_lens))

    # ---------------- Algorithm C: metaheuristics ---------------------------
    log("Algorithm C - metaheuristics")
    ga_gens = 300 if q else 1500
    add(repeated("Metaheuristic: Genetic Algorithm (DEAP)", "Metaheuristic",
                 lambda D_, s: genetic_algorithm(D_, seed=s, generations=ga_gens)[:3] + ({},),
                 seeds[:3], D, start, "generations (summed over runs)"))
    sa_it = 200_000 if q else 2_000_000
    add(repeated("Metaheuristic: Simulated Annealing", "Metaheuristic",
                 lambda D_, s: simulated_annealing(D_, seed=s, n_iter=sa_it), seeds, D, start,
                 "proposed moves (summed over runs)"))
    tb_it = 1000 if q else 5000
    add(repeated("Metaheuristic: Tabu Search", "Metaheuristic",
                 lambda D_, s: tabu_search(D_, seed=s, n_iter=tb_it), seeds, D, start,
                 "iterations (summed over runs)"))
    aco_it = 100 if q else 500
    add(repeated("Metaheuristic: Ant Colony (MAX-MIN AS)", "Metaheuristic",
                 lambda D_, s: ant_colony(D_, seed=s, n_iter=aco_it), seeds, D, start,
                 "colony iterations (summed over runs)"))
    gls_t = 5 if q else args.gls_time
    tour, L, nsol, el = ortools_gls(D, start=start, time_limit_s=gls_t)
    add(SolverResult("Metaheuristic: OR-Tools Routing + Guided Local Search", "Metaheuristic",
                     tour, L, el, nsol, "improving solutions found",
                     status=f"time-limited ({gls_t:.0f}s), no optimality proof",
                     notes="Distances rounded to whole metres inside the routing model"))

    # ---------------- Algorithm D: hybrid -----------------------------------
    log("Algorithm D - hybrid")
    add(hybrid(D, start=start, seed=args.seed, generations=200 if q else 600,
               verify=True, verify_time_limit_s=args.exact_time))

    # ---------------- Algorithm A: exact ------------------------------------
    log("Algorithm A - exact optimization")
    lp = subtour_lp_bound(D)
    log(f"  Subtour-LP (Held-Karp) bound: {lp['lower_bound_km']:.3f} km "
        f"({lp['rounds']} LP rounds, {lp['cuts']} cuts, integral={lp['integral']})")
    dfj = add(solve_dfj_ortools(D, start=start, time_limit_s=args.exact_time))
    dfj_h = add(solve_dfj_highs(D, start=start, time_limit_s=args.exact_time))
    incumbent = min((r for r in results if r.tour), key=lambda r: r.length_km)
    add(solve_mtz_ortools(D, start=start, time_limit_s=30 if q else args.mtz_time))
    add(solve_cpsat_circuit(D, start=start, time_limit_s=30 if q else args.cpsat_time,
                            seed=args.seed))

    # ---------------- Validation of every tour ------------------------------
    log("Validating every route")
    validations = {}
    for r in results:
        if r.tour is None:
            continue
        validations[r.algorithm] = validate_route(r.tour, D, start, r.length_km)

    # ---------------- Best solution & certification -------------------------
    shortest = min(r.length_km for r in results if r.tour)
    tied = [r for r in results if r.tour and r.length_km <= shortest + 1e-6]
    # Attribute the reported route to a certifying exact solver when one reached it,
    # otherwise to the first algorithm (in run order) that found it.
    best = next((r for r in tied if r.proven_optimal and r.family == "Exact"), tied[0])
    certified = [r for r in results if r.proven_optimal and r.family == "Exact"]
    opt_len = None
    if certified:
        opt_len = min(r.length_km for r in certified)
        # A proven optimum cannot be beaten by any valid tour; check consistency.
        if best.length_km < opt_len - 1e-6:
            raise RuntimeError("A tour beat the 'proven' optimum - certificate inconsistent")
    # Lower bound for gap reporting: best of proven optimum or any valid bound.
    bounds = [r.lower_bound_km for r in results if r.lower_bound_km is not None
              and r.status.startswith(("OPTIMAL", "FEASIBLE"))]
    best_lb = opt_len if opt_len is not None else max(bounds + [lp["lower_bound_km"]])
    # Which algorithms reached the best length / the same cycle.
    reached = [r.algorithm for r in results if r.tour and r.length_km <= best.length_km + 1e-6]
    best_tour = rotate_to_start(best.tour, start)
    optimized_validation = validate_route(best_tour, D, start, tour_length(best_tour, D))
    distinct_optima = sum(
        1 for r in results if r.tour and r.length_km <= best.length_km + 1e-6
        and not same_cycle(r.tour, best_tour))
    # Start-state independence: the cycle length is identical for every rotation.
    rot_lengths = [tour_length(rotate_to_start(best_tour, s), D) for s in range(len(df))]
    rotation_invariant = max(rot_lengths) - min(rot_lengths) < 1e-6

    summary = {
        "version": __version__, "python": platform.python_version(),
        "dataset": ds_name, "start_state": df.state[start], "seed": args.seed,
        "quick_mode": q, "units_display": args.units,
        "distance_model": "Haversine great-circle, R = 6371.0088 km (NOT road distance)",
        "distance_checks": dchecks,
        "initial_route_km": initial.length_km,
        "optimized_route_km": best.length_km,
        "improvement_pct": 100 * (initial.length_km - best.length_km) / initial.length_km,
        "optimized_found_by": best.algorithm,
        "algorithms_reaching_best": reached,
        "proven_optimal": opt_len is not None and abs(best.length_km - opt_len) < 1e-6,
        "certificates": [r.algorithm for r in certified],
        "lower_bound_km": best_lb,
        "optimality_gap_pct": 100 * (best.length_km - best_lb) / best_lb,
        "subtour_lp": lp,
        "held_karp_gap_pct": 100 * (best.length_km - lp["lower_bound_km"]) / lp["lower_bound_km"],
        "alternative_optimal_cycles_seen": distinct_optima,
        "start_rotation_invariant": rotation_invariant,
        "optimized_route_validation": optimized_validation,
        "initial_route": [df.code[i] for i in initial.tour] + [df.code[initial.tour[0]]],
        "optimized_route": [df.code[i] for i in best_tour] + [df.code[best_tour[0]]],
        "incumbent_before_exact_km": incumbent.length_km,
    }

    # ---------------- Outputs -----------------------------------------------
    def legs(tour):
        rows, cum = [], 0.0
        for k in range(len(tour)):
            a, b = tour[k], tour[(k + 1) % len(tour)]
            cum += D[a, b]
            rows.append({"leg": k + 1, "from_code": df.code[a], "from_state": df.state[a],
                         "to_code": df.code[b], "to_state": df.state[b],
                         "distance_km": round(D[a, b], 3),
                         "distance_mi": round(D[a, b] / KM_PER_MILE, 3),
                         "cumulative_km": round(cum, 3),
                         "cumulative_mi": round(cum / KM_PER_MILE, 3)})
        return pd.DataFrame(rows)

    legs(initial.tour).to_csv(out / "initial_route.csv", index=False)
    legs(best_tour).to_csv(out / "optimized_route.csv", index=False)

    comp = []
    for r in results:
        comp.append({
            "algorithm": r.algorithm, "family": r.family,
            "length_km": None if r.length_km is None else round(r.length_km, 3),
            "length_mi": None if r.length_km is None else round(r.length_km / KM_PER_MILE, 3),
            "gap_to_best_lb_pct": None if r.length_km is None
            else round(max(0.0, 100 * (r.length_km - best_lb) / best_lb), 4),
            "improvement_vs_initial_pct": None if r.length_km is None
            else round(100 * (initial.length_km - r.length_km) / initial.length_km, 3),
            "runtime_s": round(r.runtime_s, 3), "iterations": r.iterations,
            "iteration_unit": r.iteration_unit,
            "own_lower_bound_km": None if r.lower_bound_km is None else round(r.lower_bound_km, 3),
            "proven_optimal": r.proven_optimal, "status": r.status,
            "model_size": r.model_size, "notes": r.notes,
            "runs_km": [round(x, 3) for x in r.runs],
        })
    pd.DataFrame(comp).drop(columns=["runs_km"]).to_csv(out / "algorithm_comparison.csv",
                                                       index=False)
    (out / "results.json").write_text(json.dumps(
        {"summary": summary, "algorithms": comp,
         "validation": {k: v for k, v in validations.items()}}, indent=2, default=float))

    title = f"50-state TSP - {ds_name} - start {df.state[start]}"
    route_map_html(df, D, initial.tour, best_tour, start, out / "route_map.html", title,
                   initial.length_km, best.length_km, args.units)
    route_map_png(df, initial.tour, best_tour, start, out / "route_map.png", title,
                  args.units, initial.length_km, best.length_km)
    comparison_png(comp, best.length_km, out / "algorithm_comparison.png", args.units)
    write_report(out / "REPORT.md", summary, comp, df, D, best_tour, initial.tour, args)
    log(f"Best: {best.length_km:,.3f} km = {best.length_km / KM_PER_MILE:,.3f} mi "
        f"(proven optimal: {summary['proven_optimal']}); outputs in {out}")
    return summary


if __name__ == "__main__":
    main()
