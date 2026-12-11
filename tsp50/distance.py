"""Great-circle (Haversine) distance model and distance-matrix validation.

IMPORTANT: every distance in this project is a straight-line great-circle
distance over a spherical Earth ("as the crow flies"). It is NOT road travel
distance: real driving routes are typically 15-40 % longer, and Alaska and
Hawaii cannot be reached by road from the contiguous states at all.
"""
from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088  # IUGG mean Earth radius
KM_PER_MILE = 1.609344  # exact, international mile


def km_to_miles(km):
    return np.asarray(km) / KM_PER_MILE if np.ndim(km) else km / KM_PER_MILE


def miles_to_km(mi):
    return np.asarray(mi) * KM_PER_MILE if np.ndim(mi) else mi * KM_PER_MILE


def haversine_km(lat1, lon1, lat2, lon2):
    """Haversine great-circle distance in km (inputs in decimal degrees)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _law_of_cosines_km(lat, lon):
    """Independent formula (spherical law of cosines) used only to cross-check."""
    p = np.radians(lat)
    l = np.radians(lon)
    c = (np.sin(p)[:, None] * np.sin(p)[None, :]
         + np.cos(p)[:, None] * np.cos(p)[None, :] * np.cos(l[:, None] - l[None, :]))
    return EARTH_RADIUS_KM * np.arccos(np.clip(c, -1.0, 1.0))


def distance_matrix(lat, lon) -> tuple[np.ndarray, float]:
    """Full n x n Haversine matrix in km.

    Returns (D, raw_asymmetry). The raw floating-point matrix is mirrored from
    its upper triangle so D is exactly symmetric; raw_asymmetry reports the
    largest |D_ij - D_ji| before mirroring (expected ~1e-12 km).
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    raw = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    raw_asym = float(np.max(np.abs(raw - raw.T)))
    upper = np.triu(raw, 1)
    D = upper + upper.T
    np.fill_diagonal(D, 0.0)
    return D, raw_asym


def validate_distance_matrix(D: np.ndarray, lat, lon, raw_asym: float) -> dict:
    """Run structural and numerical checks. Raises AssertionError on failure."""
    n = D.shape[0]
    checks = {}
    checks["shape"] = D.shape == (n, n) and n == 50
    checks["all_finite"] = bool(np.isfinite(D).all())
    checks["zero_diagonal"] = bool(np.all(np.diag(D) == 0.0))
    off = D[~np.eye(n, dtype=bool)]
    checks["positive_off_diagonal"] = bool(np.all(off > 0.0))
    checks["exactly_symmetric"] = bool(np.array_equal(D, D.T))
    checks["raw_asymmetry_km"] = raw_asym
    checks["raw_asymmetry_ok"] = raw_asym < 1e-6
    checks["max_le_half_circumference"] = bool(D.max() <= np.pi * EARTH_RADIUS_KM + 1e-9)
    # Triangle inequality D[i,k] <= D[i,j] + D[j,k] (great-circle is a metric).
    viol = D[:, None, :] - (D[:, :, None] + D[None, :, :])
    worst = float(viol.max())
    checks["triangle_inequality_max_violation_km"] = worst
    checks["triangle_inequality_ok"] = worst <= 1e-7
    # Cross-check against an independent formula.
    L = _law_of_cosines_km(np.asarray(lat, float), np.asarray(lon, float))
    np.fill_diagonal(L, 0.0)
    diff = float(np.max(np.abs(L - D)))
    checks["law_of_cosines_max_diff_km"] = diff
    checks["law_of_cosines_agree"] = diff < 1e-3  # arccos loses precision near 0
    checks["min_km"] = float(off.min())
    checks["max_km"] = float(D.max())
    failed = [k for k, v in checks.items() if isinstance(v, bool) and not v]
    checks["passed"] = not failed
    if failed:
        raise AssertionError(f"Distance matrix validation failed: {failed}")
    return checks
