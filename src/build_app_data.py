"""Slim, sid-sorted files for the Streamlit app (fast per-series reads).

  results/app/history.parquet   every series-day: sales, price, discount, availability, orders
  results/app/series.parquet    one row per series: names, category, dates, evaluation status
  results/app/features.parquet  model features for the test window + the 14 future days
                                (the what-if simulator edits these rows and re-runs the model)

Run:  python -m src.build_app_data
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config as C
from .data import load_long
from .features import FEATURE_FILE
from .protocol import load_protocol

APP = C.RESULTS / "app"


def main():
    APP.mkdir(parents=True, exist_ok=True)
    p = load_protocol()
    df = load_long()
    df["max_discount"] = df[C.DISCOUNT_COLS].max(axis=1).astype("float32")
    hist = df[["sid", C.DATE, C.TARGET, "sell_price_main", "max_discount", "availability", "total_orders"]]
    hist = hist.sort_values(["sid", C.DATE])
    pq.write_table(pa.Table.from_pandas(hist, preserve_index=False), APP / "history.parquet", row_group_size=20_000)

    v = df[df[C.TARGET].notna()]
    ts = pd.Timestamp(p.test_start)
    g = v.groupby("sid")
    ser = df.drop_duplicates("sid")[["sid", C.SERIES_ID, "product_unique_id", "name", "warehouse",
                                     "L1_category_name_en", "L2_category_name_en", "L3_category_name_en"]].copy()
    ser = ser.set_index("sid").join(pd.DataFrame({
        "first_date": g[C.DATE].min(), "last_date": g[C.DATE].max(), "n_valid_days": g.size(),
        "dev_mean_sales": v[v[C.DATE] < ts].groupby("sid")[C.TARGET].mean(),
        "n_dev_days": v[v[C.DATE] < ts].groupby("sid").size(),
        "n_test_days": v[v[C.DATE] >= ts].groupby("sid").size(),
    })).reset_index()
    ser["n_dev_days"] = ser["n_dev_days"].fillna(0).astype(int)
    ser["n_test_days"] = ser["n_test_days"].fillna(0).astype(int)
    ser["status"] = np.select([(ser["n_test_days"] > 0) & (ser["n_dev_days"] > 0),
                               (ser["n_test_days"] > 0) & (ser["n_dev_days"] == 0)],
                              ["evaluated", "excluded (no valid development observation)"],
                              "no test-window rows (delisted earlier)")
    for c in ("warehouse", "L1_category_name_en", "L2_category_name_en", "L3_category_name_en", "name"):
        ser[c] = ser[c].astype(str)
    ser[C.SERIES_ID] = ser[C.SERIES_ID].astype(str)
    ser["label"] = ser["name"] + " @ " + ser["warehouse"] + "  (id " + ser[C.SERIES_ID] + ")"
    ser.to_parquet(APP / "series.parquet", index=False)

    tbl = pq.read_table(FEATURE_FILE, pre_buffer=False, filters=[(C.DATE, ">=", ts)])
    tbl = tbl.sort_by([("sid", "ascending"), (C.DATE, "ascending")])
    pq.write_table(tbl, APP / "features.parquet", row_group_size=5_000)
    meta = {"n_series": int(len(ser)), "status_counts": ser["status"].value_counts().to_dict(),
            "feature_rows": tbl.num_rows}
    (APP / "meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
