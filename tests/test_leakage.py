"""Proof that the feature pipeline obeys the 14-day rule (PDF section 5).

Idea: pick a cutoff date c and REPLACE every outcome-like value (sales,
total_orders, availability) on days > c with random noise.  A prediction for any
day t <= c + 14 may only use information up to t - 14 <= c, so EVERY feature on
those days must be bit-for-bit identical to the uncorrupted build.

Negative control: the same test with horizon 13 (one day too fresh) MUST detect
a difference on day c + 14 -- this shows the test is able to catch leakage.

Run:  python -m pytest tests -q          or     python -m tests.test_leakage
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config as C
from src.data import load_long
from src.features import build_features, feature_list, fit_encoders
from src.protocol import compute_protocol

CUTOFFS = ["2022-06-15", "2023-12-01"]
N_SERIES = 600


def _subset() -> tuple[pd.DataFrame, dict]:
    df = load_long()
    p = compute_protocol(df)
    enc = fit_encoders(df, pd.Timestamp(p.test_start))
    rng = np.random.default_rng(0)
    u = df["sid"].unique()
    sids = rng.choice(u, min(N_SERIES, len(u)), replace=False)
    return df[df["sid"].isin(sids)].reset_index(drop=True), enc


def _corrupt(df: pd.DataFrame, cutoff: pd.Timestamp, seed: int = 1) -> pd.DataFrame:
    out = df.copy()
    after = out[C.DATE] > cutoff
    rng = np.random.default_rng(seed)
    for c in C.OUTCOME_LIKE:
        noise = rng.uniform(0, 5000, after.sum()).astype(np.float32)
        # keep NaN pattern (missing days stay missing) but change every value
        out.loc[after, c] = np.where(out.loc[after, c].isna(), np.nan, noise)
    return out


def _compare(df, enc, cutoff, horizon):
    a, groups = build_features(df, horizon, enc, keep_all_rows=True)
    b, _ = build_features(_corrupt(df, cutoff), horizon, enc, keep_all_rows=True)
    feats = feature_list(groups) + ["scale"]
    dates = pd.Series(pd.to_datetime(a[C.DATE]))
    safe = (dates <= cutoff + pd.Timedelta(days=14)).to_numpy()
    edge = (dates == cutoff + pd.Timedelta(days=14)).to_numpy()
    later = (dates > cutoff + pd.Timedelta(days=14)).to_numpy()
    changed_safe = [f for f in feats if not np.array_equal(a[f][safe], b[f][safe], equal_nan=True)]
    changed_edge = [f for f in feats if not np.array_equal(a[f][edge], b[f][edge], equal_nan=True)]
    changed_later = [f for f in feats if not np.array_equal(a[f][later], b[f][later], equal_nan=True)]
    return {"n_features": len(feats), "rows_checked_safe": int(safe.sum()),
            "features_changed_on_days_le_cutoff_plus_14": changed_safe,
            "features_changed_on_day_cutoff_plus_14": changed_edge,
            "n_features_changed_after_cutoff_plus_14": len(changed_later)}


def run() -> dict:
    df, enc = _subset()
    report = {}
    for c in CUTOFFS:
        cutoff = pd.Timestamp(c)
        report[c] = {"horizon_14": _compare(df, enc, cutoff, 14),
                     "negative_control_horizon_13": _compare(df, enc, cutoff, 13)}
    return report


def test_fourteen_day_rule():
    rep = run()
    for c, r in rep.items():
        ok = r["horizon_14"]
        assert ok["features_changed_on_days_le_cutoff_plus_14"] == [], (c, ok)
        assert ok["n_features_changed_after_cutoff_plus_14"] > 0, "test not sensitive"
        bad = r["negative_control_horizon_13"]
        assert len(bad["features_changed_on_day_cutoff_plus_14"]) > 0, "negative control failed"


if __name__ == "__main__":
    rep = run()
    (C.RESULTS / "leakage_test.json").write_text(json.dumps(rep, indent=2))
    for c, r in rep.items():
        g, b = r["horizon_14"], r["negative_control_horizon_13"]
        print(f"cutoff {c}: horizon 14 -> {len(g['features_changed_on_days_le_cutoff_plus_14'])} of "
              f"{g['n_features']} features changed on days <= cutoff+14 "
              f"({g['rows_checked_safe']:,} rows checked); {g['n_features_changed_after_cutoff_plus_14']} "
              f"change later (sensitivity OK)")
        print(f"            horizon 13 (negative control) -> {len(b['features_changed_on_day_cutoff_plus_14'])} "
              f"features changed on day cutoff+14: {b['features_changed_on_day_cutoff_plus_14'][:6]}")
