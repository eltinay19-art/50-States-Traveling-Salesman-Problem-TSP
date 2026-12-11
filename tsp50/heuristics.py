"""Algorithm B - construction and local-search heuristics (own implementations).

All local searches are exact-delta, numpy-vectorised, and run until no
improving move exists (a true local optimum for their neighbourhood).
"""
from __future__ import annotations

import numpy as np

from .core import EPS


def nearest_neighbor(D, start: int) -> list[int]:
    n = D.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = [start]
    visited[start] = True
    cur = start
    for _ in range(n - 1):
        d = np.where(visited, np.inf, D[cur])
        cur = int(np.argmin(d))
        tour.append(cur)
        visited[cur] = True
    return tour


def two_opt(tour, D) -> tuple[list[int], int]:
    """2-opt (segment reversal), best move per anchor edge, until 2-optimal."""
    t = np.array(tour)
    n = len(t)
    moves = 0
    improved = True
    while improved:
        improved = False
        for i in range(n - 2):
            a, b = t[i], t[i + 1]
            j = np.arange(i + 2, n if i > 0 else n - 1)
            if j.size == 0:
                continue
            c, d = t[j], t[(j + 1) % n]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            k = int(np.argmin(delta))
            if delta[k] < -EPS:
                jj = j[k]
                t[i + 1:jj + 1] = t[i + 1:jj + 1][::-1]
                moves += 1
                improved = True
    return [int(v) for v in t], moves


def or_opt(tour, D, max_seg=3) -> tuple[list[int], int]:
    """Or-opt: relocate a segment of 1..max_seg cities (optionally reversed)."""
    t = np.array(tour)
    n = len(t)
    moves = 0
    improved = True
    while improved:
        improved = False
        for L in range(1, max_seg + 1):
            for s in range(n):
                r = np.roll(t, -s)
                seg, rest = r[:L], r[L:]
                s0, s1 = seg[0], seg[-1]
                prev, nxt = rest[-1], rest[0]
                gain = D[prev, s0] + D[s1, nxt] - D[prev, nxt]
                p, q = rest[:-1], rest[1:]
                ins_fwd = D[p, s0] + D[s1, q] - D[p, q]
                ins_rev = D[p, s1] + D[s0, q] - D[p, q]
                kf, kr = int(np.argmin(ins_fwd)), int(np.argmin(ins_rev))
                if ins_fwd[kf] <= ins_rev[kr]:
                    k, cost, piece = kf, ins_fwd[kf], seg
                else:
                    k, cost, piece = kr, ins_rev[kr], seg[::-1]
                if cost - gain < -EPS:
                    t = np.concatenate([rest[:k + 1], piece, rest[k + 1:]])
                    moves += 1
                    improved = True
    return [int(v) for v in t], moves


def three_opt(tour, D) -> tuple[list[int], int]:
    """Full 3-opt: remove 3 edges and evaluate all 7 reconnections
    (3 are 2-opt moves, 4 are pure 3-opt moves incl. segment exchange)."""
    t = np.array(tour)
    n = len(t)
    moves = 0
    improved = True
    while improved:
        improved = False
        for i in range(n - 2):
            for j in range(i + 1, n - 1):
                k = np.arange(j + 1, n)
                a, s1a, s1b, s2a = t[i], t[i + 1], t[j], t[j + 1]
                s2b, f = t[k], t[(k + 1) % n]
                old = D[a, s1a] + D[s1b, s2a] + D[s2b, f]
                cand = np.stack([
                    D[a, s1b] + D[s1a, s2a] + D[s2b, f],   # 1: rev S1, S2
                    D[a, s1a] + D[s1b, s2b] + D[s2a, f],   # 2: S1, rev S2
                    D[a, s1b] + D[s1a, s2b] + D[s2a, f],   # 3: rev S1, rev S2
                    D[a, s2a] + D[s2b, s1a] + D[s1b, f],   # 4: S2, S1
                    D[a, s2a] + D[s2b, s1b] + D[s1a, f],   # 5: S2, rev S1
                    D[a, s2b] + D[s2a, s1a] + D[s1b, f],   # 6: rev S2, S1
                    D[a, s2b] + D[s2a, s1b] + D[s1a, f],   # 7: rev S2, rev S1
                ]) - old
                c, kk = np.unravel_index(int(np.argmin(cand)), cand.shape)
                if cand[c, kk] < -EPS:
                    kv = int(k[kk])
                    X = np.concatenate([t[kv + 1:], t[:i + 1]])
                    S1, S2 = t[i + 1:j + 1], t[j + 1:kv + 1]
                    body = {0: (S1[::-1], S2), 1: (S1, S2[::-1]), 2: (S1[::-1], S2[::-1]),
                            3: (S2, S1), 4: (S2, S1[::-1]), 5: (S2[::-1], S1),
                            6: (S2[::-1], S1[::-1])}[int(c)]
                    t = np.concatenate([X, body[0], body[1]])
                    moves += 1
                    improved = True
                    break  # indices changed; restart inner scan from new tour
            # continue outer loop with updated t
    return [int(v) for v in t], moves


def local_search(tour, D) -> tuple[list[int], dict]:
    """Variable-neighbourhood descent: 2-opt -> Or-opt -> 3-opt until none improves."""
    counts = {"2opt": 0, "oropt": 0, "3opt": 0, "rounds": 0}
    t = list(tour)
    while True:
        counts["rounds"] += 1
        t, m2 = two_opt(t, D)
        t, mo = or_opt(t, D)
        t, m3 = three_opt(t, D)
        counts["2opt"] += m2
        counts["oropt"] += mo
        counts["3opt"] += m3
        if mo == 0 and m3 == 0:
            return t, counts
