"""Download, load and clean the Rohlik sales (1D) dataset.

The fev parquet stores ONE ROW PER SERIES with the time-varying columns as lists.
We flatten it to a long table (one row per series-day) with pyarrow, check that
every series lies on a regular daily grid (so a positional shift of k rows is a
k-calendar-day lag), and apply a few documented cleaning steps.

Run:  python -m src.data
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import config as C

LONG_FILE = C.DATA_PROCESSED / "long.parquet"
CLEANING_LOG = C.RESULTS / "cleaning_log.json"


def download(force: bool = False) -> None:
    """Download the exact parquet file the project uses (30.5 MB)."""
    if C.RAW_FILE.exists() and not force:
        return
    print(f"Downloading {C.DATASET_URL}")
    urllib.request.urlretrieve(C.DATASET_URL, C.RAW_FILE)


def _flatten(table: pa.Table) -> pd.DataFrame:
    """Series-per-row (list columns) -> long DataFrame (row per series-day)."""
    list_cols = [f.name for f in table.schema if pa.types.is_list(f.type)]
    static_cols = [f.name for f in table.schema if f.name not in list_cols]
    lengths = pc.list_value_length(table[C.DATE]).to_numpy()
    out = {}
    for c in static_cols:
        out[c] = np.repeat(table[c].to_numpy(zero_copy_only=False), lengths)
    for c in list_cols:
        arr = pc.list_flatten(table[c].combine_chunks())
        assert len(arr) == lengths.sum(), c
        out[c] = arr.to_numpy(zero_copy_only=False)
    return pd.DataFrame(out)


def build_long() -> tuple[pd.DataFrame, dict]:
    download()
    table = pq.read_table(C.RAW_FILE)
    raw_series = table.num_rows
    df = _flatten(table)
    log: dict = {"raw_series": int(raw_series), "raw_rows": int(len(df))}

    df[C.DATE] = pd.to_datetime(df[C.DATE])
    float_cols = [c for c in df.columns if c not in C.STATIC + [C.SERIES_ID, C.DATE]]
    for c in float_cols:
        df[c] = df[c].astype("float32")

    df = df.sort_values([C.SERIES_ID, C.DATE], kind="stable").reset_index(drop=True)

    # ---- regular daily grid check (critical: lags are computed positionally)
    same = df[C.SERIES_ID].values[1:] == df[C.SERIES_ID].values[:-1]
    step = np.diff(df[C.DATE].values).astype("timedelta64[D]").astype(int)
    assert (step[same] == 1).all(), "a series is not on a regular daily grid"
    dup = df.duplicated([C.SERIES_ID, C.DATE]).sum()
    assert dup == 0, "duplicate (series, day) rows"
    log["regular_daily_grid"] = True

    # ---- missing target = product not listed that day (all covariates missing too)
    miss = df[C.TARGET].isna()
    log["rows_missing_target"] = int(miss.sum())
    log["share_missing_target"] = float(miss.mean())
    cov_missing_when_target_missing = {
        c: float(df.loc[miss, c].isna().mean()) for c in C.KNOWN_IN_ADVANCE + ["total_orders", "availability"]
    }
    log["covariate_missing_share_on_missing_target_rows"] = cov_missing_when_target_missing

    # ---- cleaning 1: negative discounts are data errors -> clip to 0
    neg = {}
    for c in C.DISCOUNT_COLS:
        n = int((df[c] < 0).sum())
        neg[c] = {"n_negative": n, "min_before": float(df[c].min())}
        df[c] = df[c].clip(lower=0)
    log["negative_discounts_clipped_to_0"] = neg

    # ---- cleaning 2: discounts >= 1 would mean a free product -> cap below 1
    over = {c: int((df[c] >= 1).sum()) for c in C.DISCOUNT_COLS}
    for c in C.DISCOUNT_COLS:
        df[c] = df[c].clip(upper=0.99)
    log["discounts_ge_1_capped"] = over

    # ---- sanity checks on the target and price
    log["negative_sales"] = int((df[C.TARGET] < 0).sum())
    log["nonpositive_prices"] = int((df["sell_price_main"] <= 0).sum())
    log["share_zero_sales_of_valid"] = float((df.loc[~miss, C.TARGET] == 0).mean())

    # ---- project dataset: stratified random subset of whole series (about C.SUBSET_ROWS rows)
    df, log["subset"] = select_subset(df)

    # ---- static helper: product "type" = name without the variant suffix
    df["name_prefix"] = df["name"].str.rsplit("_", n=1).str[0]
    log["n_name_prefixes"] = int(df["name_prefix"].nunique())

    for c in C.STATIC + ["name_prefix", C.SERIES_ID]:
        if c != "product_unique_id":
            df[c] = df[c].astype("category")
    df["product_unique_id"] = df["product_unique_id"].astype("int32")
    df["sid"] = df[C.SERIES_ID].cat.codes.astype("int32")   # integer series index
    log["final_rows"] = int(len(df))
    log["final_series"] = int(df["sid"].nunique())
    return df, log


def select_subset(df: pd.DataFrame, target_rows: int = C.SUBSET_ROWS, seed: int = C.SEED):
    """Keep a random set of WHOLE series (every day of each kept series) with about `target_rows` rows.
    Stratified by warehouse: in every warehouse, series are taken in random order until that warehouse's
    share of the rows is reached, so the warehouse mix of the full dataset is kept."""
    sid = df[C.SERIES_ID].astype(str)
    counts = sid.value_counts()
    wh = df.groupby(sid, sort=False)["warehouse"].first()
    frac = target_rows / len(df)
    rng = np.random.default_rng(seed)
    keep = []
    for w in sorted(wh.unique()):
        ids = np.array(sorted(wh.index[wh == w]))
        rng.shuffle(ids)
        quota, got = frac * counts[ids].sum(), 0
        for i in ids:
            if got >= quota:
                break
            keep.append(i)
            got += counts[i]
    sub = df[sid.isin(set(keep))].reset_index(drop=True)
    full_l1, sub_l1 = df["L1_category_name_en"].astype(str).unique(), sub["L1_category_name_en"].astype(str).unique()
    info = {"method": "stratified (by warehouse) random sample of whole series, seed " + str(seed),
            "target_rows": target_rows, "full_rows": int(len(df)), "full_series": int(counts.size),
            "rows": int(len(sub)), "series": len(keep),
            "row_share_by_warehouse_full": df["warehouse"].astype(str).value_counts(normalize=True).round(4).to_dict(),
            "row_share_by_warehouse_subset": sub["warehouse"].astype(str).value_counts(normalize=True).round(4).to_dict(),
            "L1_categories_full": int(len(full_l1)), "L1_categories_subset": int(len(sub_l1)),
            "first_date_full": str(df[C.DATE].min().date()), "first_date_subset": str(sub[C.DATE].min().date()),
            "last_date_full": str(df[C.DATE].max().date()), "last_date_subset": str(sub[C.DATE].max().date())}
    (C.RESULTS / "subset_series.json").write_text(json.dumps({**info, "series_ids": sorted(keep)}, indent=2))
    return sub, info


def load_long() -> pd.DataFrame:
    if not LONG_FILE.exists():
        main()
    return pd.read_parquet(LONG_FILE)


def main() -> None:
    df, log = build_long()
    df.to_parquet(LONG_FILE, index=False)
    CLEANING_LOG.write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    print(f"saved {LONG_FILE} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
