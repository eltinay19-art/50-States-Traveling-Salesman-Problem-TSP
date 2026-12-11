# 50 U.S. States — Shortest Round-Trip Route (TSP)

A Python optimization system that finds — and **mathematically certifies** — the
shortest closed tour visiting each of the 50 U.S. states exactly once, under a
great-circle (Haversine) distance model. It implements and compares exact,
heuristic, metaheuristic and hybrid methods, validates every route
automatically, and writes an interactive map plus a full report.

Results for each dataset are in `outputs/<dataset>/REPORT.md` (generated from the run;
no numbers in this README are hand-written results).

---

## 1. Quick start

```powershell
# 1. Dependencies (Python 3.10+). Either a normal environment:
python -m pip install -r requirements.txt
# ...or a separate folder that run.py picks up via TSP50_PYLIBS (or ./pylibs).
# On Windows keep that folder's path short: package DLL paths can exceed 260 chars.
python -m pip install --target C:\tsp50libs -r requirements.txt
$env:TSP50_PYLIBS = "C:\tsp50libs"

# 2. Run the full study (about 10-15 minutes per dataset on a laptop)
python run.py --dataset capitals --start AL --seed 42
python run.py --dataset centers  --start AL --seed 42

# Options
python run.py --help
python run.py --quick                      # reduced budgets, ~2-3 min smoke test
python run.py --start "New York" --units km
python run.py --dataset my_points.csv      # any CSV with code,state,place,lat,lon
```

Outputs per dataset (`outputs/capitals/`, `outputs/centers/`):

| File | Content |
|---|---|
| `REPORT.md` | Optimization report: metrics table, certificate, comparison, route, validation, limitations |
| `route_map.html` | Interactive map (Plotly, library inlined): initial vs optimized route, direction arrows, per-leg hover, start star, toggle buttons. The basemap outline is fetched from Plotly's CDN when opened, so it needs internet access (or `topojson_url` pointing at local copies of Plotly's topojson files) |
| `web/index.html` + `web/world_110m.json` | Same map for hosting on a web server: the basemap ships beside the page, so it needs no outside fetches (Plotly basemap data, derived from Natural Earth) |
| `route_map.png` | Static map |
| `algorithm_comparison.png` / `.csv` | Length, gap, time, iterations, status for every algorithm |
| `initial_route.csv`, `optimized_route.csv` | Leg-by-leg routes with km, mi and cumulative distance |
| `distance_matrix_km.csv`, `distance_matrix_mi.csv` | Full 50 × 50 matrices |
| `results.json` | Everything above plus every validation check, machine-readable |

Reproducibility: every stochastic component takes a seed (`--seed`, default 42);
exact methods are deterministic up to solver internals. Runtimes vary by machine.

---

## 2. Data

| Dataset | File | Point per state |
|---|---|---|
| `capitals` (default) | `data/state_capitals.csv` | State capital city (decimal degrees, WGS84) |
| `centers` | `data/state_geographic_centers.csv` | Approximate geographic center (rounded published USGS-style values; a few km to ~20 km of error is possible — replace with authoritative values for production use) |

The loader checks there are exactly 50 unique, correct postal codes and that
every coordinate lies inside the 50-state bounding box.

---

## 3. Mathematical formulation

Let *V* = {1,…,50} be the states and *d(i,j)* the Haversine distance.

### 3.1 Asymmetric form with MTZ (as specified)

Variables: *x(i,j)* ∈ {0,1} (travel i → j), *u(i)* ∈ [1, n−1] for i ≠ r (r = start).

```
min  Z = Σ_i Σ_{j≠i} d(i,j) · x(i,j)
s.t. Σ_{j≠i} x(i,j) = 1                       ∀ i          (one outgoing)
     Σ_{j≠i} x(j,i) = 1                       ∀ i          (one incoming)
     u(i) − u(j) + (n−1)·x(i,j) ≤ n−2         ∀ i≠j, i,j≠r (MTZ subtour elimination)
     x(i,j) ∈ {0,1}
```

The MTZ constraints force an increasing order label along the route, so any cycle
not through r is infeasible → one continuous tour that returns to r.
Size for n = 50: 2,450 binaries, 49 continuous, 2,452 constraints.

### 3.2 Symmetric form with DFJ (stronger; primary exact method)

Because *d* is symmetric, use one variable per undirected edge *x_e*, e = {i,j}:

```
min  Σ_e d_e · x_e
s.t. Σ_{e ∋ v} x_e = 2                        ∀ v ∈ V      (enter once + leave once)
     Σ_{e ⊆ S} x_e ≤ |S| − 1                  ∀ S ⊂ V, 2 ≤ |S| ≤ n−1   (DFJ subtour elimination)
     x_e ∈ {0,1}
```

The DFJ family has exponentially many constraints, but its LP relaxation is
much tighter than MTZ's (it equals the Held–Karp bound). They are generated
**lazily** (cutting-plane method):

1. Solve the MILP with the degree constraints and the cuts found so far, to
   proven optimality (branch and bound, zero relative gap).
2. Find the connected components of the chosen edges.
3. One component → it is a Hamiltonian cycle → **optimal** (see §5). Otherwise
   add a DFJ cut for each component and go to 1.

Every requirement of the problem statement maps onto these constraints:
exactly one in/out per state (degree = 2), no disconnected cycles (DFJ / MTZ),
one continuous tour containing all 50 states that returns to its start (a single
Hamiltonian cycle; the start only fixes where it is read from).

---

## 4. Algorithms

| | Method | Implementation |
|---|---|---|
| **A. Exact** | DFJ lazy cutting planes + B&B | OR-Tools `pywraplp` + SCIP (`tsp50/exact.py`) |
| | DFJ lazy cutting planes + B&B (independent certificate) | SciPy `milp` + HiGHS |
| | Subtour-LP / Held–Karp bound with fractional cut separation (components + Stoer–Wagner min cut) | SciPy `linprog` + own union-find / Stoer–Wagner (NetworkX not required) |
| | MTZ MILP (time-limited, cold start) | OR-Tools + SCIP |
| | CP-SAT with global `AddCircuit` constraint | OR-Tools CP-SAT |
| **B. Heuristic** | Nearest Neighbour (from start; best of 50 starts) | own (`tsp50/heuristics.py`) |
| | 2-opt, Or-opt, full 3-opt (all 7 reconnections), VND combining them | own, numpy-vectorized exact deltas |
| | Multi-start VND (50 NN starts + random starts) | own |
| **C. Metaheuristic** | Genetic Algorithm (OX1 crossover, inversion/swap mutation, tournament, elitism) | DEAP (`tsp50/metaheuristics.py`) |
| | Simulated Annealing (2-opt moves, geometric cooling, calibrated T0) | own |
| | Tabu Search (full 2-opt neighbourhood, edge tabu list, aspiration) | own |
| | Ant Colony Optimization (MAX–MIN Ant System) | own |
| | Routing solver + Guided Local Search | OR-Tools (primary engine) |
| **D. Hybrid** | NN from all 50 starts → GA seeded with them → 2-opt/Or-opt/3-opt on the 40 best distinct individuals → exact DFJ verification | `tsp50/hybrid.py` |

Design choices for a fair comparison: pure metaheuristics start from random
permutations and do no local-search polish; each runs with several seeds and the
report shows best, mean, std and worst. If the hybrid's exact stage finds a
shorter tour than its heuristic stages, the certified tour is kept ("preserve
the best solution") and the gap of the heuristic stages is reported.

---

## 5. How optimality is established (and when it is not)

* The DFJ master problem is a **relaxation** of the TSP (it has only some of the
  subtour constraints), so its optimum is a lower bound on every tour. When that
  optimum is itself a single tour, the bound is attained → global optimum.
  This is reported as `proven_optimal` only when the solver returns OPTIMAL with
  zero relative MIP gap **and** the solution is one Hamiltonian cycle.
* The same proof is produced twice, on two unrelated solver stacks (SCIP via
  OR-Tools, HiGHS via SciPy). The tour length is then recomputed from the
  distance matrix, independent of the solvers.
* Gaps for every other algorithm are measured against this proven value (or, if
  no proof is reached in the time limit, against the best valid lower bound,
  and the report says so explicitly).
* CP-SAT's "OPTIMAL" is with respect to distances rounded to metres, so it is
  shown as corroboration, not used as the certificate.
* The run fails loudly if any tour ever beats a "proven" optimum.

---

## 6. Distance model and validation

* Haversine, R = 6,371.0088 km (IUGG mean radius); 1 mi = 1.609344 km exactly.
* 50 × 50 matrix, mirrored from its upper triangle so it is exactly symmetric
  (the raw floating-point asymmetry is reported, ~1e-12 km).
* Checks: shape, finiteness, zero diagonal, positive off-diagonal, exact
  symmetry, triangle inequality over all 125,000 triples, cross-check against
  the spherical law of cosines, maximum ≤ half the Earth's circumference.
* **Straight-line ≠ road distance.** Road routes are longer, and Alaska and
  Hawaii cannot be driven to from the lower 48; the model answers "shortest
  great-circle tour", not "shortest drive".

Every route from every algorithm is validated (`tsp50/validation.py`): all 50
states present, none repeated or missing, continuous legs, start = end =
configured start, out-degree = in-degree = 1 on the induced x(i,j), a single
cycle with no subtours, and the recomputed length matches the reported length.

---

## 7. Code layout

```
run.py                 CLI pipeline: runs everything, validates, writes outputs
tsp50/data.py          dataset loading + checks, start-state resolution
tsp50/distance.py      Haversine matrix, unit conversion, matrix validation
tsp50/core.py          SolverResult type, tour utilities
tsp50/exact.py         DFJ (SCIP, HiGHS), subtour-LP bound, MTZ, CP-SAT circuit
tsp50/heuristics.py    NN, 2-opt, Or-opt, 3-opt, VND
tsp50/metaheuristics.py GA (DEAP), SA, Tabu, ACO (MMAS), OR-Tools GLS
tsp50/hybrid.py        Algorithm D
tsp50/validation.py    route validation
tsp50/visualize.py     Plotly interactive map, Matplotlib figures
tsp50/report.py        REPORT.md writer
```
