"""Exploratory Data Analysis (marking-scheme item 1: EDA & Preprocessing, 2 marks).

Produces results/eda_summary.json and the figures in results/figures/eda/.  Everything
that informs a modelling choice is computed on DEVELOPMENT data only (the test window
appears in time plots purely as a shaded region, never as an input to a decision).

Run:  python -m src.eda
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import config as C
from .data import CLEANING_LOG, load_long
from .features import FEATURE_FILE
from .plotstyle import (BLUE, CAT, GREEN, ORANGE, RED, SEQ, TEXT2, bar_highlight, plt, savefig,
                        shade_splits)
from .protocol import load_protocol

FIG = C.FIGURES / "eda"


def main():
    p = load_protocol()
    df = load_long()
    valid = df[C.TARGET].notna()
    dv = df[valid]
    dev = dv[dv[C.DATE] < pd.Timestamp(p.test_start)]
    S = {}

    # ------------------------------------------------------------------ 0. structure
    stat = df.drop_duplicates("sid")
    S["structure"] = {
        "rows_long": int(len(df)), "valid_rows": int(valid.sum()), "series": int(df["sid"].nunique()),
        "products": int(stat["product_unique_id"].nunique()), "warehouses": int(stat["warehouse"].nunique()),
        "L1_categories": int(stat["L1_category_name_en"].nunique()),
        "L2_categories": int(stat["L2_category_name_en"].nunique()),
        "L3_categories": int(stat["L3_category_name_en"].nunique()),
        "L4_categories": int(stat["L4_category_name_en"].nunique()),
        "first_date": str(df[C.DATE].min().date()), "last_date": str(df[C.DATE].max().date()),
        "products_by_n_warehouses": stat.groupby("product_unique_id")["warehouse"].nunique()
                                        .value_counts().sort_index().to_dict(),
    }
    S["series_per_warehouse"] = stat["warehouse"].value_counts().to_dict()
    S["series_per_L1"] = stat["L1_category_name_en"].value_counts().to_dict()

    # ------------------------------------------------------------------ 1. timeline + splits
    daily = dv.groupby(C.DATE)[C.TARGET].sum()
    active = dv.groupby(C.DATE)["sid"].nunique()
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax in axes:
        shade_splits(ax, p)
    axes[0].plot(daily.index, daily.values / 1e3, color=BLUE, lw=1.0)
    axes[0].set_ylabel("units sold per day (thousands)")
    axes[0].set_title("Total daily sales across all 7 warehouses (train | validation | test)")
    axes[1].plot(active.index, active.values, color=BLUE, lw=1.2)
    axes[1].set_ylabel("listed product-warehouse series")
    axes[1].set_title("Number of series with a valid observation each day")
    savefig(fig, FIG / "eda_01_timeline_splits.png")

    # ------------------------------------------------------------------ 2. composition
    comp = stat.pivot_table(index="warehouse", columns="L1_category_name_en", values="sid", aggfunc="count",
                            observed=True).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(comp.values, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", SEQ), aspect="auto")
    ax.set_xticks(range(comp.shape[1]), comp.columns)
    ax.set_yticks(range(comp.shape[0]), comp.index)
    ax.grid(False)
    for i in range(comp.shape[0]):
        for j in range(comp.shape[1]):
            v = comp.values[i, j]
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=9,
                    color="white" if v > comp.values.max() * 0.55 else "#191919")
    ax.set_title("Number of series by warehouse and L1 category")
    fig.colorbar(im, ax=ax, shrink=0.8)
    savefig(fig, FIG / "eda_02_composition.png")
    S["composition_warehouse_x_L1"] = comp.to_dict()

    # ------------------------------------------------------------------ 3. coverage / missing days
    g = df.groupby("sid")
    first_valid = dv.groupby("sid")[C.DATE].min()
    last_valid = dv.groupby("sid")[C.DATE].max()
    miss_share = 1 - dv.groupby("sid").size() / g.size()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].hist(first_valid, bins=40, color=BLUE)
    axes[0].set_title("First listed day of each series")
    axes[1].hist(last_valid, bins=40, color=BLUE)
    axes[1].axvline(pd.Timestamp(p.test_start), color=ORANGE, lw=1.5)
    axes[1].text(pd.Timestamp(p.test_start), axes[1].get_ylim()[1] * 0.9, " test start", color=TEXT2, fontsize=8)
    axes[1].set_title("Last listed day of each series")
    axes[2].hist(miss_share * 100, bins=40, color=BLUE)
    axes[2].set_title("Missing (not listed) days inside a series, %")
    for ax in axes[:2]:
        ax.tick_params(axis="x", rotation=30)
    savefig(fig, FIG / "eda_03_coverage.png")
    S["missing"] = {
        "share_rows_missing_target": float(1 - valid.mean()),
        "median_missing_share_per_series": float(miss_share.median()),
        "series_ending_before_test": int((last_valid < pd.Timestamp(p.test_start)).sum()),
        "series_starting_in_test": int((first_valid >= pd.Timestamp(p.test_start)).sum()),
        "missing_share_by_warehouse": (1 - df.groupby("warehouse", observed=True)[C.TARGET]
                                       .apply(lambda s: s.notna().mean())).round(4).to_dict(),
    }

    # ------------------------------------------------------------------ 4. target distribution
    y = dev[C.TARGET]
    S["target_dev"] = {"mean": float(y.mean()), "median": float(y.median()), "std": float(y.std()),
                       "p99": float(y.quantile(0.99)), "max": float(y.max()), "share_zero": float((y == 0).mean()),
                       "share_non_integer": float((y % 1 != 0).mean()), "skewness": float(y.skew())}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].hist(np.log10(y + 1), bins=60, color=BLUE)
    axes[0].set_xlabel("log10(units sold + 1)")
    axes[0].set_title("Daily sales per series is heavily right-skewed")
    cats = sorted(dev["L1_category_name_en"].unique())
    data = [np.log10(dev.loc[dev["L1_category_name_en"] == c, C.TARGET] + 1) for c in cats]
    bp = axes[1].boxplot(data, vert=False, labels=cats, showfliers=False, patch_artist=True, widths=0.55)
    for b in bp["boxes"]:
        b.set(facecolor="#cce3fd", edgecolor=BLUE)
    axes[1].set_xlabel("log10(units sold + 1)")
    axes[1].set_title("Sales level by L1 category")
    savefig(fig, FIG / "eda_04_target_distribution.png")

    # ------------------------------------------------------------------ 5. warehouse trends
    wk = dv.groupby(["warehouse", pd.Grouper(key=C.DATE, freq="W")], observed=True)[C.TARGET].sum().reset_index()
    whs = sorted(dv["warehouse"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.5), sharex=True)
    for ax, wh in zip(axes.ravel(), whs):
        s = wk[wk["warehouse"] == wh]
        shade_splits(ax, p, label=False)
        ax.plot(s[C.DATE], s[C.TARGET] / 1e3, color=BLUE, lw=1.2)
        ax.set_title(wh, fontsize=10)
        ax.tick_params(axis="x", rotation=40, labelsize=8)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Weekly units sold per warehouse (thousands); shaded = validation / test", fontweight="bold")
    savefig(fig, FIG / "eda_05_warehouse_trends.png")

    # ------------------------------------------------------------------ 6/7. weekly and yearly seasonality (relative)
    dev = dev.assign(smean=dev.groupby("sid")[C.TARGET].transform("mean"))
    gd = dev.groupby(["warehouse", dev[C.DATE].dt.dayofweek], observed=True)
    dow = (gd[C.TARGET].sum() / gd["smean"].sum()).unstack(0)          # sales-weighted index
    gm = dev.groupby(dev[C.DATE].dt.month)
    mon = gm[C.TARGET].sum() / gm["smean"].sum()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for i, wh in enumerate(dow.columns):
        axes[0].plot(range(7), dow[wh].values, color=CAT[i], marker="o", ms=4, lw=1.6, label=wh)
    axes[0].set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    axes[0].axhline(1, color=TEXT2, lw=0.8)
    axes[0].set_ylabel("sales / series mean")
    axes[0].set_title("Weekly pattern by warehouse")
    axes[0].legend(fontsize=8, ncol=2)
    bar_highlight(axes[1], [str(m) for m in mon.index], mon.values, fmt="{:.2f}", horizontal=False)
    axes[1].axhline(1, color=TEXT2, lw=0.8)
    axes[1].set_xlabel("month")
    axes[1].set_title("Yearly pattern (all warehouses)")
    savefig(fig, FIG / "eda_06_seasonality.png")
    S["weekday_index"] = dow.round(3).to_dict()
    S["month_index"] = mon.round(3).to_dict()

    # ------------------------------------------------------------------ 8-10. events, discounts, availability
    fr = pq.read_table(FEATURE_FILE, pre_buffer=False, columns=["sid", C.DATE, "y", "scale", "holiday", "shops_closed",
                                              "closed_next1", "closed_next2", "hol_next1", "max_discount",
                                              "availability_t", "school_holidays"],
                       filters=[(C.DATE, "<", pd.Timestamp(p.test_start))]).to_pandas()
    fr["rel"] = fr["y"] / fr["scale"]
    ev = np.select([fr["shops_closed"] > 0, (fr["closed_next1"] > 0) | (fr["closed_next2"] > 0),
                    fr["holiday"] > 0, fr["hol_next1"] > 0, fr["school_holidays"] > 0],
                   ["shops closed", "1-2 days before closure", "public holiday", "day before holiday",
                    "school holiday"], "normal day")
    def lift(keys):
        """Sales-weighted lift = sum(y) / sum(scale): robust, unlike the mean of ratios (which tiny
        scales of brand-new products dominate)."""
        g = fr.groupby(keys, observed=True)
        return pd.DataFrame({"mean": g["y"].sum() / g["scale"].sum(), "size": g.size()})

    evs = lift(ev).sort_values("mean")
    disc = pd.cut(fr["max_discount"], [-1, 0, 0.1, 0.2, 0.3, 0.5, 1],
                  labels=["0", "0-10%", "10-20%", "20-30%", "30-50%", ">50%"])
    ds = lift(disc)
    av = pd.cut(fr["availability_t"], [0, 0.5, 0.8, 0.95, 0.999, 1.0],
                labels=["<50%", "50-80%", "80-95%", "95-99.9%", "100%"])
    avs = lift(av)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    bar_highlight(axes[0], list(evs.index), evs["mean"].values, fmt="{:.2f}")
    axes[0].axvline(1, color=TEXT2, lw=0.8)
    axes[0].set_title("Sales vs recent level, by calendar event")
    axes[0].set_xlabel("Σ sales / Σ usual level (1 = usual)")
    bar_highlight(axes[1], [str(i) for i in ds.index], ds["mean"].values, fmt="{:.2f}", horizontal=False)
    axes[1].axhline(1, color=TEXT2, lw=0.8)
    axes[1].set_title("Promotion lift: sales vs recent level")
    axes[1].set_xlabel("maximum discount on the day")
    bar_highlight(axes[2], [str(i) for i in avs.index], avs["mean"].values, fmt="{:.2f}", horizontal=False)
    axes[2].set_title("Stock-outs censor demand")
    axes[2].set_xlabel("availability on the day (outcome-like)")
    savefig(fig, FIG / "eda_07_events_promotions_availability.png")
    S["event_lift"] = evs.round(4).to_dict()
    S["discount_lift"] = {str(k): v for k, v in ds["mean"].round(4).items()}
    S["discount_row_share"] = float((fr["max_discount"] > 0).mean())
    S["availability_lift"] = {str(k): v for k, v in avs["mean"].round(4).items()}
    S["share_rows_availability_lt_1"] = float((fr["availability_t"] < 0.999).mean())
    del fr

    # ------------------------------------------------------------------ 11. total_orders (outcome-like)
    wo = dev.groupby(["warehouse", C.DATE], observed=True).agg(orders=("total_orders", "mean"),
                                                               sales=(C.TARGET, "sum")).reset_index()
    corr = wo.groupby("warehouse", observed=True).apply(lambda d: d["orders"].corr(d["sales"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    wwk = wo.groupby(["warehouse", pd.Grouper(key=C.DATE, freq="W")], observed=True)["orders"].mean().reset_index()
    for i, wh in enumerate(whs):
        s = wwk[wwk["warehouse"] == wh]
        axes[0].plot(s[C.DATE], s["orders"], color=CAT[i], lw=1.3, label=wh)
    axes[0].set_title("total_orders per warehouse (weekly mean) - realised daily, so outcome-like")
    axes[0].legend(fontsize=8, ncol=2)
    bar_highlight(axes[1], list(corr.index), corr.values, fmt="{:.2f}")
    axes[1].set_title("Correlation of daily orders with daily units sold")
    savefig(fig, FIG / "eda_08_total_orders.png")
    S["orders_sales_corr"] = corr.round(3).to_dict()

    # ------------------------------------------------------------------ 12. autocorrelation (why 14-day lags still work)
    rng = np.random.default_rng(0)
    long_series = dev.groupby("sid").size()
    cand = long_series[long_series > 400].index
    pick = rng.choice(cand, min(400, len(cand)), replace=False)
    acf = np.zeros(57); cnt = 0
    for s in pick:
        x = dev.loc[dev["sid"] == s].set_index(C.DATE)[C.TARGET].asfreq("D")
        r = [x.autocorr(k) for k in range(57)]
        if np.isfinite(r).all():
            acf += np.array(r); cnt += 1
    acf /= max(cnt, 1)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.axvspan(0.5, 13.5, color="#fdecea", zorder=0)
    ax.text(7, acf[1:].max(), "not allowed (t-13 ... t)", ha="center", color=RED, fontsize=9)
    ax.vlines(range(1, 57), 0, acf[1:], color=[ORANGE if k % 7 == 0 else BLUE for k in range(1, 57)], lw=2)
    ax.axvline(13.5, color=RED, lw=1.2, ls="--")
    ax.set_xlabel("lag (days)")
    ax.set_ylabel("mean autocorrelation")
    ax.set_title(f"Average autocorrelation of daily sales ({cnt} series): weekly peaks (orange) survive past the 14-day line")
    savefig(fig, FIG / "eda_09_autocorrelation.png")
    S["acf"] = {int(k): round(float(v), 3) for k, v in enumerate(acf) if k in (1, 7, 13, 14, 21, 28, 35, 56)}

    # ------------------------------------------------------------------ 13. feature-target relationships (train sample)
    from .dataset import all_features, subsample_index
    feats = all_features()
    # light sample: rows of 12% of the series (pyarrow filter), then 200k random training rows
    sids = rng.choice(dv["sid"].unique(), int(0.12 * dv["sid"].nunique()), replace=False).tolist()
    tbl = pq.read_table(FEATURE_FILE, pre_buffer=False, columns=["sid", C.DATE, "y", "L1"] + feats,
                        filters=[(C.DATE, "<", pd.Timestamp(p.val_start)), ("sid", "in", sids)])
    m = tbl.select(["sid", "y", "L1"]).to_pandas()
    idx = subsample_index(len(m), 200_000, seed=3)
    Xs = pd.DataFrame({f: tbl[f].to_numpy()[idx] for f in feats})
    ys = m["y"].to_numpy()[idx]
    del tbl
    # Pearson correlation; heavy-tailed non-negative variables are compared on the log(1 + x) scale
    Xl = Xs.apply(lambda c: np.log1p(c) if (c.min() >= 0 and c.quantile(0.99) > 50) else c)
    sp = Xl.corrwith(pd.Series(np.log1p(ys)), method="pearson")
    top = sp.abs().sort_values(ascending=False).head(25)
    fig, ax = plt.subplots(figsize=(8, 7))
    vals = sp[top.index]
    ax.barh(top.index, vals.values, color=[BLUE if v > 0 else RED for v in vals.values], height=0.7)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Pearson correlation with log(1 + sales) (top 25 features, training sample)")
    savefig(fig, FIG / "eda_10_feature_correlation.png")
    S["top_pearson_log"] = sp[top.index].round(3).to_dict()

    # ------------------------------------------------------------------ 14. PCA view of the feature space
    from sklearn.decomposition import PCA
    from .models import LinearPrep
    prep = LinearPrep(feats).fit(X_ := Xs.to_numpy(np.float32))
    Z = prep.transform(X_)
    pca = PCA(random_state=C.SEED).fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    P = pca.transform(Z)[:, :2]
    l1 = m["L1"].to_numpy()[idx]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(range(1, len(cum) + 1), cum, color=BLUE)
    for k in (5, 10, 20, 40):
        axes[0].plot(k, cum[k - 1], "o", color=ORANGE, ms=6)
        axes[0].text(k, cum[k - 1] - 0.06, f"k={k}: {cum[k - 1]:.0%}", fontsize=8, color=TEXT2)
    axes[0].set_xlabel("number of principal components")
    axes[0].set_ylabel("cumulative explained variance")
    axes[0].set_title("PCA on the standardised features (training sample)")
    sub = rng.choice(len(P), 15000, replace=False)
    for i, c in enumerate(sorted(set(l1))):
        mk = l1[sub] == c
        axes[1].scatter(P[sub][mk, 0], P[sub][mk, 1], s=4, alpha=0.35, color=CAT[i], label=c)
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
    axes[1].set_title("First two components, coloured by L1 category")
    axes[1].legend(markerscale=4, fontsize=8)
    savefig(fig, FIG / "eda_11_pca.png")
    load1 = pd.Series(pca.components_[0][:len(prep.num_idx)], index=[feats[i] for i in prep.num_idx])
    S["pca"] = {"n_inputs_after_prep": int(Z.shape[1]),
                "components_for_90pct": int(np.searchsorted(cum, 0.90) + 1),
                "components_for_95pct": int(np.searchsorted(cum, 0.95) + 1),
                "variance_k5_k10_k20_k40": [round(float(cum[k - 1]), 3) for k in (5, 10, 20, 40)],
                "pc1_top_loadings": load1.abs().sort_values(ascending=False).head(8).index.tolist()}

    S["cleaning"] = json.loads(CLEANING_LOG.read_text())
    (C.RESULTS / "eda_summary.json").write_text(json.dumps(S, indent=2, default=str))
    print(json.dumps({k: S[k] for k in ("structure", "missing", "target_dev", "acf", "pca")}, indent=2, default=str))


if __name__ == "__main__":
    main()
