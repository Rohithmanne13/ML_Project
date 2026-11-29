"""Hold-out protocol (PDF section 4), implemented exactly.

1. D        = number of days in the dataset timeline (first to last date, inclusive)
2. n_test   = round(0.10 * D); the test window is the last n_test days
3. dev      = everything before the test window; split into train / validation
              BY TIME ONLY: validation = the last n_test days of dev (same length as test)
4. evaluated rows = valid (non-missing target) test rows of series that have at
              least one valid development observation; excluded series are reported
5. the test window is used once, by src/final.py, for the final numbers only

Run:  python -m src.protocol
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import pandas as pd

from . import config as C

PROTOCOL_FILE = C.RESULTS / "protocol.json"


@dataclass
class Protocol:
    first_date: str
    last_date: str
    D: int
    n_test: int
    test_start: str
    test_end: str
    val_start: str
    val_end: str
    train_start: str
    train_end: str
    n_val: int

    @property
    def test_start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.test_start)

    @property
    def val_start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.val_start)


def compute_protocol(df: pd.DataFrame) -> Protocol:
    first, last = df[C.DATE].min(), df[C.DATE].max()
    D = (last - first).days + 1
    n_test = round(C.TEST_FRACTION * D)
    test_start = last - pd.Timedelta(days=n_test - 1)
    n_val = n_test
    val_start = test_start - pd.Timedelta(days=n_val)
    return Protocol(
        first_date=str(first.date()), last_date=str(last.date()), D=int(D), n_test=int(n_test),
        test_start=str(test_start.date()), test_end=str(last.date()),
        val_start=str(val_start.date()), val_end=str((test_start - pd.Timedelta(days=1)).date()),
        train_start=str(first.date()), train_end=str((val_start - pd.Timedelta(days=1)).date()),
        n_val=int(n_val),
    )


def load_protocol() -> Protocol:
    d = json.loads(PROTOCOL_FILE.read_text())
    return Protocol(**d["protocol"])


def split_labels(dates: pd.Series, p: Protocol) -> pd.Series:
    """'train' / 'val' / 'test' label for every date (time-based only)."""
    lab = pd.Series("train", index=dates.index, dtype="object")
    lab[dates >= p.val_start_ts] = "val"
    lab[dates >= p.test_start_ts] = "test"
    return lab


def evaluation_masks(df: pd.DataFrame, p: Protocol) -> dict:
    """Boolean masks for evaluated rows in the validation and test windows.

    test:  valid test rows whose series has >= 1 valid observation before test_start
    val :  valid val rows whose series has >= 1 valid observation before val_start
           (the same rule, applied one window earlier)
    """
    valid = df[C.TARGET].notna()
    sid = df["sid"]
    has_dev = valid & (df[C.DATE] < p.test_start_ts)
    has_train = valid & (df[C.DATE] < p.val_start_ts)
    series_with_dev = set(sid[has_dev].unique())
    series_with_train = set(sid[has_train].unique())
    in_test = df[C.DATE] >= p.test_start_ts
    in_val = (df[C.DATE] >= p.val_start_ts) & ~in_test
    test_eval = valid & in_test & sid.isin(series_with_dev)
    val_eval = valid & in_val & sid.isin(series_with_train)
    return {"test_eval": test_eval, "val_eval": val_eval, "valid": valid}


def summarise(df: pd.DataFrame, p: Protocol) -> dict:
    m = evaluation_masks(df, p)
    valid = m["valid"]
    sid = df["sid"]
    in_test = df[C.DATE] >= p.test_start_ts
    s_test_rows = set(sid[valid & in_test].unique())
    s_dev = set(sid[valid & ~in_test].unique())
    excluded = sorted(s_test_rows - s_dev)
    no_test_rows = set(sid.unique()) - s_test_rows
    id_of = dict(zip(df["sid"], df[C.SERIES_ID].astype(str)))
    in_val = (df[C.DATE] >= p.val_start_ts) & ~in_test
    s_val_rows = set(sid[valid & in_val].unique())
    s_train = set(sid[valid & (df[C.DATE] < p.val_start_ts)].unique())
    return {
        "n_series_total": int(sid.nunique()),
        "test": {
            "n_series_with_test_rows": len(s_test_rows),
            "n_series_evaluated": len(s_test_rows & s_dev),
            "n_series_excluded_no_valid_dev_obs": len(excluded),
            "excluded_series_ids": [id_of[s] for s in excluded],
            "n_series_without_any_valid_test_row": len(no_test_rows),
            "n_valid_test_rows": int((valid & in_test).sum()),
            "n_evaluated_test_rows": int(m["test_eval"].sum()),
            "n_rows_dropped_from_excluded_series": int((valid & in_test).sum() - m["test_eval"].sum()),
        },
        "validation": {
            "n_series_with_val_rows": len(s_val_rows),
            "n_series_evaluated": len(s_val_rows & s_train),
            "n_series_excluded_no_valid_train_obs": len(s_val_rows - s_train),
            "n_evaluated_val_rows": int(m["val_eval"].sum()),
        },
        "rows": {
            "train_valid_rows": int((valid & (df[C.DATE] < p.val_start_ts)).sum()),
            "val_valid_rows": int((valid & in_val).sum()),
            "dev_valid_rows": int((valid & ~in_test).sum()),
        },
    }


def main() -> None:
    from .data import load_long

    df = load_long()
    p = compute_protocol(df)
    s = summarise(df, p)
    out = {"protocol": asdict(p), "summary": s,
           "notes": {
               "n_test_rule": f"n_test = round(0.10 * {p.D}) = round({0.1 * p.D:.1f}) = {p.n_test}",
               "split": "time-based only; validation = last n_test days of development data",
               "test_usage": "test window used once, by src/final.py, after all choices were made on validation",
           }}
    PROTOCOL_FILE.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items()}, indent=2)[:3000])


if __name__ == "__main__":
    main()
