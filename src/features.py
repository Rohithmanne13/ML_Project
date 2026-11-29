"""14-day-safe feature engineering (PDF section 5, "The 14-Day Rule").

Decision for day t is made at the END of day t - H (H = 14).  Therefore:
  * outcome-like columns (sales, total_orders, availability) are only used through
    `shift(H)` FIRST; lags / rolling windows / aggregates are then computed on the
    shifted array -> every statistic uses data from days <= t - H only;
  * known-in-advance columns (planned price, planned discounts, holiday / closure /
    school-holiday calendars, calendar fields) are used for day t itself;
  * static columns (product, categories, warehouse) are used as integer codes
    whose vocabulary is fitted on development data only (unseen -> -1).

`horizon` is a parameter only so that Analysis A can measure what the 14-day lead
time costs (horizon < 14 is INVALID for the task and is labelled as such).
tests/test_leakage.py proves the rule: corrupting every outcome after a cutoff
leaves all features up to cutoff + 14 days unchanged.

Run:  python -m src.features          (builds data/processed/features_h14.parquet)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config as C
from .protocol import compute_protocol

F32 = np.float32
FUTURE_DAYS = 14   # operational extension: the 14 days right after the data ends

GROUP_NAMES = ["lags", "rolling", "calendar", "events", "price_promo",
               "outcome_lagged", "static", "hierarchy"]


# =========================================================================== helpers
class SeriesGrid:
    """Positional helpers for a long frame sorted by (series, date) on a regular daily grid."""

    def __init__(self, sid: np.ndarray):
        self.n = len(sid)
        self.idx = np.arange(self.n)
        new = np.r_[True, sid[1:] != sid[:-1]]
        starts = self.idx[new]
        self.gstart = np.repeat(starts, np.diff(np.r_[starts, self.n]))
        self.pos = self.idx - self.gstart            # position inside its series

    def shift(self, v: np.ndarray, k: int) -> np.ndarray:
        """Value k rows (= k days) earlier in the same series; NaN if before the series start."""
        out = np.full(self.n, np.nan, dtype=np.float64)
        ok = self.pos >= k
        out[ok] = v[self.idx[ok] - k]
        return out

    def _cumsum(self, x: np.ndarray) -> np.ndarray:
        """Inclusive cumulative sum that RESTARTS at every series start.

        A single global cumsum would make a row's rolling sum depend (through
        floating-point rounding) on values of other series stored before it,
        including their future values; restarting per series makes every window
        sum depend only on the series' own past -> bit-exact 14-day rule."""
        return pd.Series(x).groupby(self.gstart, sort=False).cumsum().to_numpy()

    def _window(self, cs: np.ndarray, w: int) -> np.ndarray:
        lo = self.idx - w                      # last row BEFORE the window
        prev = np.where(lo >= self.gstart, cs[np.maximum(lo, 0)], 0.0)
        return cs - prev

    def roll(self, v: np.ndarray, w: int, stat: str = "mean") -> np.ndarray:
        """NaN-aware trailing window over rows [i-w+1, i] inside the same series."""
        valid = ~np.isnan(v)
        x = np.where(valid, v, 0.0)
        s = self._window(self._cumsum(x), w)
        c = self._window(self._cumsum(valid.astype(np.float64)), w)
        if stat == "count":
            return c
        mean = np.divide(s, c, out=np.full(self.n, np.nan), where=c > 0)
        if stat == "mean":
            return mean
        if stat == "std":
            s2 = self._window(self._cumsum(x * x), w)
            var = (s2 - s * s / np.maximum(c, 1)) / np.maximum(c - 1, 1)
            return np.where(c > 1, np.sqrt(np.clip(var, 0, None)), np.nan)
        raise ValueError(stat)

    def expanding_count(self, v: np.ndarray) -> np.ndarray:
        cc = np.r_[0, np.cumsum(~np.isnan(v))]
        return (cc[self.idx + 1] - cc[self.gstart]).astype(np.float64)

    def ffill_index(self, mask: np.ndarray) -> np.ndarray:
        """Row index of the most recent row (<= i, same series) where mask is True; -1 if none."""
        last = np.maximum.accumulate(np.where(mask, self.idx, -1))
        return np.where(last >= self.gstart, last, -1).astype(np.int64)

    def expanding_mean(self, v: np.ndarray) -> np.ndarray:
        """Mean of every non-missing value so far in the same series (NaN if none yet)."""
        valid = ~np.isnan(v)
        s = self._cumsum(np.where(valid, v, 0.0))
        c = self._cumsum(valid.astype(np.float64))
        return np.divide(s, c, out=np.full(self.n, np.nan), where=c > 0)


def _group_daily_roll(keys: np.ndarray, date_idx: np.ndarray, y: np.ndarray, H: int,
                      windows=(28,), n_dates: int | None = None) -> dict:
    """Mean of y per (group, day) on a regular group x day grid, shifted by H, then rolled.

    Returns, for every input row, the rolled value at (its group, its day)."""
    n_dates = n_dates or int(date_idx.max()) + 1
    n_groups = int(keys.max()) + 1
    valid = ~np.isnan(y)
    flat = keys[valid].astype(np.int64) * n_dates + date_idx[valid]
    sums = np.bincount(flat, weights=y[valid], minlength=n_groups * n_dates)
    cnts = np.bincount(flat, minlength=n_groups * n_dates)
    daily = np.divide(sums, cnts, out=np.full(n_groups * n_dates, np.nan), where=cnts > 0)
    g = SeriesGrid(np.repeat(np.arange(n_groups), n_dates))
    shifted = g.shift(daily, H)
    row_flat = keys.astype(np.int64) * n_dates + date_idx
    return {w: g.roll(shifted, w, "mean")[row_flat] for w in windows}


# =========================================================================== calendar
def warehouse_calendar(df: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """One row per (warehouse, day) with the known-in-advance calendar flags + event distances.

    The flags are only present on rows where a product is listed; a calendar is a
    property of the warehouse's country/region, so we take the max over products and
    fill days with no listed product with 0.  Future days (after the data) are 0:
    there are no public holidays, shop closures or school holidays in CZ / DE (Hesse,
    Bavaria) / HU between 2024-06-03 and 2024-06-16 (documented assumption)."""
    flags = C.CALENDAR_FLAG_COLS
    cal = df.groupby(["warehouse", C.DATE], observed=True)[flags].max()
    whs = df["warehouse"].cat.categories
    full = pd.MultiIndex.from_product([whs, pd.date_range(first, last, freq="D")],
                                      names=["warehouse", C.DATE])
    cal = cal.reindex(full).fillna(0).astype(F32).reset_index()
    out = []
    for _, g in cal.groupby("warehouse", observed=True, sort=False):
        g = g.sort_values(C.DATE).copy()
        for col, short in (("holiday", "hol"), ("shops_closed", "closed")):
            f = g[col].to_numpy() > 0
            n = len(f)
            idx = np.arange(n)
            nxt = np.minimum.accumulate(np.where(f, idx, n + 999)[::-1])[::-1]
            prv = np.maximum.accumulate(np.where(f, idx, -999))
            g[f"days_to_next_{short}"] = np.minimum(nxt - idx, 30).astype(F32)
            g[f"days_since_{short}"] = np.minimum(idx - prv, 30).astype(F32)
            g[f"{short}_next1"] = np.r_[f[1:], False].astype(F32)
            g[f"{short}_next2"] = np.r_[f[2:], False, False].astype(F32)
            g[f"{short}_prev1"] = np.r_[False, f[:-1]].astype(F32)
        out.append(g)
    return pd.concat(out, ignore_index=True)


# =========================================================================== encoders
STATIC_CODE_COLS = {
    "warehouse": "wh_code", "L1_category_name_en": "l1_code", "L2_category_name_en": "l2_code",
    "L3_category_name_en": "l3_code", "L4_category_name_en": "l4_code", "name_prefix": "prefix_code",
    "product_unique_id": "product_code",
}


def fit_encoders(df: pd.DataFrame, test_start: pd.Timestamp) -> dict:
    """Integer vocabularies for static columns, fitted on DEVELOPMENT rows only."""
    dev = df[(df[C.DATE] < test_start) & df[C.TARGET].notna()]
    return {c: {v: i for i, v in enumerate(sorted(pd.unique(dev[c].astype(str))))}
            for c in STATIC_CODE_COLS}


def apply_encoder(col: pd.Series, mapping: dict) -> np.ndarray:
    return col.astype(str).map(mapping).fillna(-1).to_numpy(F32)   # unseen -> -1


# =========================================================================== future rows
def extend_future(df: pd.DataFrame, days: int = FUTURE_DAYS) -> pd.DataFrame:
    """Append rows up to `days` days after the last date for series active in the final week.

    Outcome-like columns are unknown (NaN).  Known-in-advance columns: price carried
    forward from the last listed day, discounts 0 (no promotion planned unless the
    user edits it in the UI), calendar flags 0 (see warehouse_calendar).  Gap days
    between a series' last row and the data end are added as missing rows so the
    regular daily grid is preserved."""
    last = df[C.DATE].max()
    recent = df.loc[(df[C.DATE] > last - pd.Timedelta(days=7)) & df[C.TARGET].notna(), "sid"].unique()
    sub = df[df["sid"].isin(recent)]
    tail = sub.groupby("sid", sort=False).tail(1).set_index("sid")
    price = sub.dropna(subset=["sell_price_main"]).groupby("sid")["sell_price_main"].last()
    rows = []
    for s, r in tail.iterrows():
        dates = pd.date_range(r[C.DATE] + pd.Timedelta(days=1), last + pd.Timedelta(days=days))
        rows.append(pd.DataFrame({"sid": s, C.DATE: dates}))
    fut = pd.concat(rows, ignore_index=True)
    static = tail[[C.SERIES_ID, "product_unique_id", "name", "name_prefix", "warehouse",
                   "L1_category_name_en", "L2_category_name_en", "L3_category_name_en",
                   "L4_category_name_en"]]
    fut = fut.join(static, on="sid")
    for c in C.OUTCOME_LIKE:
        fut[c] = np.nan
    is_after = fut[C.DATE] > last
    fut["sell_price_main"] = np.where(is_after, fut["sid"].map(price), np.nan)
    for c in C.DISCOUNT_COLS + C.CALENDAR_FLAG_COLS:
        fut[c] = np.where(is_after, 0.0, np.nan)
    fut["is_future"] = is_after.to_numpy()
    out = pd.concat([df.assign(is_future=False), fut], ignore_index=True)
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].astype(df[c].dtype)
        elif df[c].dtype == np.float32:
            out[c] = out[c].astype(F32)
    return out.sort_values(["sid", C.DATE], kind="stable").reset_index(drop=True)


# =========================================================================== main builder
def build_features(df: pd.DataFrame, horizon: int = C.HORIZON, encoders: dict | None = None,
                   keep_all_rows: bool = False) -> tuple[dict, dict]:
    """Return (columns dict, feature-group dict).

    df must be sorted by (sid, date) on a regular daily grid per series.  Output rows:
    every row with a valid target, plus future rows if df contains them.  Columns are
    returned as a dict of 1-D arrays (memory-friendly; see to_frame / write_parquet)."""
    H = int(horizon)
    df = df.sort_values(["sid", C.DATE], kind="stable").reset_index(drop=True)
    sid = df["sid"].to_numpy()
    grid = SeriesGrid(sid)
    first = df[C.DATE].min()
    date_idx = (df[C.DATE] - first).dt.days.to_numpy()
    n_dates = int(date_idx.max()) + 1
    y = df[C.TARGET].to_numpy(np.float64)
    is_future = df["is_future"].to_numpy() if "is_future" in df else np.zeros(len(df), bool)
    keep = ~np.isnan(y) | is_future
    if keep_all_rows:
        keep[:] = True
    enc = encoders
    cols: dict[str, np.ndarray] = {}
    groups: dict[str, list[str]] = {g: [] for g in GROUP_NAMES}

    def add(name, arr, group):
        cols[name] = np.asarray(arr)[keep].astype(F32)
        if group:
            groups[group].append(name)

    # ------------------------------------------------------------------ outcome known at decision time
    yH = grid.shift(y, H)                                   # sales on day t-H
    rm = {w: grid.roll(yH, w, "mean") for w in (7, 14, 28, 56, 112, 364)}
    hist_mean = grid.expanding_mean(yH)                     # mean of the whole known history

    # hierarchy means (group x day, shifted by H BEFORE rolling)
    l3_codes = apply_encoder(df["L3_category_name_en"], enc["L3_category_name_en"])
    wh_codes = apply_encoder(df["warehouse"], enc["warehouse"])
    _, key_l3wh = np.unique((np.maximum(l3_codes, 0) * 100 + np.maximum(wh_codes, 0)).astype(np.int64),
                            return_inverse=True)
    _, key_prod = np.unique(df["product_unique_id"].to_numpy(), return_inverse=True)
    _, key_wh = np.unique(wh_codes, return_inverse=True)
    h_l3wh = _group_daily_roll(key_l3wh, date_idx, y, H, (28,), n_dates)[28]
    h_prod = _group_daily_roll(key_prod, date_idx, y, H, (28,), n_dates)[28]
    h_wh = _group_daily_roll(key_wh, date_idx, y, H, (7, 28), n_dates)

    # scale = typical level known at decision time (fallback chain); normalises the
    # target (z = y / scale) and the lag features so one global model fits all series.
    scale = rm[28].copy()
    for alt in (rm[112], rm[364], hist_mean, h_prod, h_l3wh):
        scale = np.where(np.isnan(scale), alt, scale)
    # no history anywhere (first days of a brand-new product AND category): constant prior 0.
    # (a global median would use future data and break the 14-day rule)
    scale = np.where(np.isnan(scale), 0.0, scale) + 1.0
    add("scale", scale, None)

    # ------------------------------------------------------------------ G1 lags (raw + relative)
    lags = list(range(H, H + 8)) + [k for k in (14, 21, 28, 35, 42, 49, 56) if k > H + 7] + [364]
    for k in lags:
        a = yH if k == H else grid.shift(y, k)
        add(f"lag_{k}", a, "lags")
        add(f"rel_lag_{k}", a / scale, "lags")
    del a

    # ------------------------------------------------------------------ G2 rolling / series statistics
    for w, a in rm.items():
        add(f"rmean_{w}", a, "rolling")
        add(f"rel_rmean_{w}", a / scale, "rolling")
    add("rstd_7", grid.roll(yH, 7, "std"), "rolling")
    rstd28 = grid.roll(yH, 28, "std")
    add("rstd_28", rstd28, "rolling")
    add("cv_28", rstd28 / (rm[28] + 1), "rolling")
    del rstd28
    first_swd = H + ((7 - H % 7) % 7)                       # first same-weekday lag >= H
    swd_lags = [first_swd + 7 * j for j in range(5)]
    swd = np.nanmean(np.vstack([grid.shift(y, k) for k in swd_lags]), axis=0)
    add("swd_mean_5", swd, "rolling")
    add("rel_swd_mean_5", swd / scale, "rolling")
    s16 = np.zeros(grid.n); c16 = np.zeros(grid.n)
    for j in range(16):
        a = grid.shift(y, first_swd + 7 * j)
        ok = ~np.isnan(a)
        s16[ok] += a[ok]; c16 += ok
    swd16 = np.divide(s16, c16, out=np.full(grid.n, np.nan), where=c16 > 0)
    add("weekday_index_16w", (swd16 + 1) / (rm[112] + 1), "rolling")
    del s16, c16, swd16, a
    last_i = grid.ffill_index(~np.isnan(yH))
    last_obs = np.where(last_i >= 0, yH[np.maximum(last_i, 0)], np.nan)
    add("last_obs", last_obs, "rolling"); add("rel_last_obs", last_obs / scale, "rolling")
    add("days_since_obs", np.where(last_i >= 0, grid.idx - last_i, np.nan), "rolling")
    sale_i = grid.ffill_index(np.nan_to_num(yH) > 0)
    add("days_since_sale", np.where(sale_i >= 0, grid.idx - sale_i, np.nan), "rolling")
    del last_i, sale_i, last_obs
    add("hist_len", grid.expanding_count(yH), "rolling")
    add("valid_share_28", grid.roll(yH, 28, "count") / 28.0, "rolling")
    add("zero_share_28", grid.roll(np.where(np.isnan(yH), np.nan, (yH == 0).astype(float)), 28, "mean"),
        "rolling")
    add("trend_7_28", (rm[7] + 1) / (rm[28] + 1), "rolling")
    add("trend_28_112", (rm[28] + 1) / (rm[112] + 1), "rolling")

    # ------------------------------------------------------------------ G8 hierarchy
    add("l3wh_rmean_28", h_l3wh, "hierarchy")
    add("product_allwh_rmean_28", h_prod, "hierarchy")
    add("wh_rmean_28", h_wh[28], "hierarchy")
    add("wh_trend_7_28", (h_wh[7] + 1) / (h_wh[28] + 1), "hierarchy")
    add("rel_to_l3wh", (rm[28] + 1) / (h_l3wh + 1), "hierarchy")
    add("rel_l3wh", h_l3wh / scale, "hierarchy")
    add("rel_product_allwh", h_prod / scale, "hierarchy")
    rm28 = rm[28]
    del h_l3wh, h_prod, h_wh, rm, hist_mean, swd

    # ------------------------------------------------------------------ G5 outcome-like covariates, lagged H
    av = df["availability"].to_numpy(np.float64)
    avH = grid.shift(av, H)
    add(f"avail_lag_{H}", avH, "outcome_lagged")
    add("avail_rmean_7", grid.roll(avH, 7, "mean"), "outcome_lagged")
    add("avail_rmean_28", grid.roll(avH, 28, "mean"), "outcome_lagged")
    del av, avH
    to = df["total_orders"].to_numpy(np.float64)
    toH = grid.shift(to, H)
    add(f"orders_lag_{H}", toH, "outcome_lagged")
    add("orders_rmean_7", grid.roll(toH, 7, "mean"), "outcome_lagged")
    o28 = grid.roll(toH, 28, "mean")
    add("orders_rmean_28", o28, "outcome_lagged")
    add("orders_swd_mean_5", np.nanmean(np.vstack([grid.shift(to, k) for k in swd_lags]), axis=0),
        "outcome_lagged")
    who = _group_daily_roll(key_wh, date_idx, to, H, (7, 28), n_dates)
    add("wh_orders_rmean_7", who[7], "outcome_lagged")
    add("wh_orders_trend_7_28", who[7] / who[28], "outcome_lagged")
    add("units_per_order_28", rm28 / o28 * 1000.0, "outcome_lagged")
    del to, toH, o28, who

    # ------------------------------------------------------------------ G3 calendar (known in advance)
    d = df[C.DATE]
    add("dow", d.dt.dayofweek.to_numpy(), "calendar")
    add("dom", d.dt.day.to_numpy(), "calendar")
    add("month", d.dt.month.to_numpy(), "calendar")
    add("weekofyear", d.dt.isocalendar().week.astype(int).to_numpy(), "calendar")
    add("dayofyear", d.dt.dayofyear.to_numpy(), "calendar")
    add("is_weekend", (d.dt.dayofweek >= 5).to_numpy(), "calendar")
    add("days_to_month_end", (d.dt.days_in_month - d.dt.day).to_numpy(), "calendar")

    # ------------------------------------------------------------------ G4 events (known calendars)
    cal = warehouse_calendar(df, first, df[C.DATE].max())
    cal_cols = [c for c in cal.columns if c not in ("warehouse", C.DATE)]
    cal_wh = apply_encoder(cal["warehouse"], enc["warehouse"]).astype(np.int64)
    cal_di = (cal[C.DATE] - first).dt.days.to_numpy()
    lut = np.full((len(enc["warehouse"]) + 1) * n_dates, -1, dtype=np.int64)
    lut[np.maximum(cal_wh, 0) * n_dates + cal_di] = np.arange(len(cal))
    rowpos = lut[np.maximum(wh_codes, 0).astype(np.int64) * n_dates + date_idx]
    for c in cal_cols:
        add(c, cal[c].to_numpy()[rowpos], "events")
    del cal, lut, rowpos

    # ------------------------------------------------------------------ G4b price & promotion (known)
    price = df["sell_price_main"].to_numpy(np.float64)
    disc = df[C.DISCOUNT_COLS].to_numpy(np.float64)
    max_disc = np.nanmax(np.where(np.isnan(disc), 0, disc), axis=1)
    add("price", price, "price_promo")
    add("log_price", np.log1p(price), "price_promo")
    for i, c in enumerate(C.DISCOUNT_COLS):
        add(c, disc[:, i], "price_promo")
    add("max_discount", max_disc, "price_promo")
    add("n_discount_types", (np.nan_to_num(disc) > 0).sum(axis=1), "price_promo")
    eff = price * (1 - max_disc)
    add("effective_price", eff, "price_promo")
    pH = grid.shift(price, H)
    add(f"price_ratio_lag{H}", price / pH, "price_promo")
    add("price_ratio_rmean28", price / grid.roll(pH, 28, "mean"), "price_promo")
    add("eff_price_ratio_rmean28", eff / grid.roll(grid.shift(eff, H), 28, "mean"), "price_promo")
    mdH = np.where(np.isnan(pH), np.nan, grid.shift(max_disc, H))
    disc_freq = grid.roll(mdH, 28, "mean")
    add("discount_rmean_28", disc_freq, "price_promo")
    add("discount_vs_usual", max_disc - np.nan_to_num(disc_freq), "price_promo")
    del price, disc, eff, pH, mdH, disc_freq

    # ------------------------------------------------------------------ G6 static (codes fitted on dev)
    for col, name in STATIC_CODE_COLS.items():
        add(name, apply_encoder(df[col], enc[col]), "static")

    # ------------------------------------------------------------------ metadata (not model inputs)
    meta = {
        "sid": sid[keep].astype(np.int32),
        C.SERIES_ID: df[C.SERIES_ID].astype(str).to_numpy()[keep],
        C.DATE: df[C.DATE].to_numpy()[keep],
        "y": y[keep].astype(F32),
        "warehouse": df["warehouse"].astype(str).to_numpy()[keep],
        "L1": df["L1_category_name_en"].astype(str).to_numpy()[keep],
        "L2": df["L2_category_name_en"].astype(str).to_numpy()[keep],
        "name": df["name"].astype(str).to_numpy()[keep],
        # outcome on day t, kept ONLY for post-hoc error analysis -- never a model input
        "availability_t": df["availability"].to_numpy(F32)[keep],
        "is_future": is_future[keep],
    }
    return {**meta, **cols}, groups


def to_frame(cols: dict) -> pd.DataFrame:
    return pd.DataFrame(cols)


def write_parquet(cols: dict, path) -> None:
    pq.write_table(pa.table(cols), path)


FEATURE_FILE = C.DATA_PROCESSED / "features_h14.parquet"
GROUPS_FILE = C.RESULTS / "feature_groups.json"
ENCODERS_FILE = C.MODELS_DIR / "encoders.json"


def feature_list(groups: dict) -> list[str]:
    return [f for g in groups.values() for f in g]


def load_groups() -> dict:
    return json.loads(GROUPS_FILE.read_text())


def main(horizon: int = C.HORIZON) -> None:
    import time
    from .data import load_long

    t0 = time.time()
    df = load_long()
    p = compute_protocol(df)
    enc = fit_encoders(df, pd.Timestamp(p.test_start))
    df = extend_future(df)
    cols, groups = build_features(df, horizon, enc)
    del df
    out_file = C.DATA_PROCESSED / f"features_h{horizon}.parquet"
    write_parquet(cols, out_file)
    if horizon == C.HORIZON:
        GROUPS_FILE.write_text(json.dumps(groups, indent=2))
        ENCODERS_FILE.write_text(json.dumps(enc))
    n_rows = len(cols["y"])
    print(f"features h={horizon}: {n_rows:,} rows, {len(feature_list(groups))} model features, "
          f"{time.time() - t0:.0f}s -> {out_file}")
    for g, c in groups.items():
        print(f"  {g:15s} {len(c):3d}  {c[:5]}{' ...' if len(c) > 5 else ''}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else C.HORIZON)
