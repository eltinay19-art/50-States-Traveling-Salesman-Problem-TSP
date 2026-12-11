"""Dataset loading and sanity checks for the 50-state point sets."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATASETS = {
    "capitals": DATA_DIR / "state_capitals.csv",
    "centers": DATA_DIR / "state_geographic_centers.csv",
}

US_STATE_CODES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL",
    "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT",
    "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI",
    "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
}


def load_dataset(name_or_path: str) -> pd.DataFrame:
    """Load a dataset by name ('capitals', 'centers') or by CSV path.

    The CSV must have columns: code, state, place, lat, lon (decimal degrees, WGS84).
    """
    path = DATASETS.get(name_or_path, Path(name_or_path))
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found: {name_or_path}")
    df = pd.read_csv(path)
    validate_dataset(df)
    return df.reset_index(drop=True)


def validate_dataset(df: pd.DataFrame) -> None:
    required = {"code", "state", "place", "lat", "lon"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    if len(df) != 50:
        raise ValueError(f"Expected 50 states, found {len(df)}")
    codes = set(df["code"])
    if codes != US_STATE_CODES:
        raise ValueError(
            f"State codes mismatch. Missing: {sorted(US_STATE_CODES - codes)}; "
            f"unexpected: {sorted(codes - US_STATE_CODES)}"
        )
    if df["code"].duplicated().any():
        raise ValueError("Duplicate state codes")
    # Loose bounding box for the 50 states (incl. Alaska and Hawaii).
    if not df["lat"].between(18.0, 72.0).all():
        raise ValueError("Latitude outside the 50-state bounding box")
    if not df["lon"].between(-180.0, -66.0).all():
        raise ValueError("Longitude outside the 50-state bounding box")


def resolve_start(df: pd.DataFrame, start: str) -> int:
    """Return the row index of a start state given by postal code or name."""
    s = start.strip().lower()
    for i, row in df.iterrows():
        if row["code"].lower() == s or row["state"].lower() == s:
            return int(i)
    raise ValueError(f"Unknown start state: {start!r}")
