"""Analysis E -- Error Analysis (2 marks).

Post-hoc analysis of the FINAL test predictions of every model (no model choice is
made from it, so it does not violate the test-once rule).  Segment definitions use
only development-period information (volume, volatility, history) or calendar /
planned-price information, plus `availability_t` (the share of day t the product was
in stock) which is an OUTCOME used here only to explain errors, never as an input.

Outputs  results/errors_by_segment.csv, errors_model_corr.csv, errors_worst_series.csv,
         errors_best_model_share.csv, errors_tree_rules.txt, errors_summary.json

Run:  python -m analyses.error_analysis
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config as C
from src.features import FEATURE_FILE
from src.final import TEST_PRED_FILE
from src.models import BASELINES, MODEL_CLASSES
from src.protocol import load_protocol

MODELS = list(MODEL_CLASSES)


def load() -> pd.DataFrame:
    p = load_protocol()
    tp = pd.read_parquet(TEST_PRED_FILE)
    tp = tp[tp["eval"]].reset_index(drop=True)
    flags = ["holiday", "shops_closed", "closed_next1", "closed_next2", "hol_next1", "school_holidays",
             "max_discount", "price_ratio_lag14", "hist_len", "dow"]
    f = pq.read_table(FEATURE_FILE, pre_buffer=False, columns=["sid", C.DATE] + flags,
                      filters=[(C.DATE, ">=", pd.Timestamp(p.test_start)),
                               (C.DATE, "<=", pd.Timestamp(p.last_date))]).to_pandas()
    f[C.DATE] = pd.to_datetime(f[C.DATE])
    tp = tp.merge(f, on=["sid", C.DATE], how="left")
    # development-period series characteristics (known before the test window)
    dev = pq.read_table(FEATURE_FILE, pre_buffer=False, columns=["sid", C.DATE, "y"],
                        filters=[(C.DATE, "<", pd.Timestamp(p.test_start))]).to_pandas()
    g = dev.groupby("sid")["y"]
    stats = pd.DataFrame({"dev_mean": g.mean(), "dev_cv": g.std() / g.mean().clip(lower=1e-9),
                          "dev_days": g.size()})
    tp = tp.join(stats, on="sid")
    tp["volume_decile"] = pd.qcut(tp["dev_mean"].rank(method="first"), 10, labels=[f"D{i}" for i in range(1, 11)])
    tp["volatility"] = pd.cut(tp["dev_cv"], [-1, 0.3, 0.5, 0.8, 1.2, np.inf],
                              labels=["CV<0.3", "0.3-0.5", "0.5-0.8", "0.8-1.2", ">1.2"])
    tp["history"] = pd.cut(tp["hist_len"], [-1, 27, 90, 365, np.inf],
                           labels=["<4 weeks", "4-13 weeks", "3-12 months", ">1 year"])
    tp["promotion"] = pd.cut(tp["max_discount"].fillna(0), [-1, 0, 0.15, 0.3, 1],
                             labels=["no discount", "discount <=15%", "15-30%", ">30%"])
    tp["price_change"] = pd.cut(tp["price_ratio_lag14"].fillna(1), [0, 0.95, 1.05, np.inf],
                                labels=["price down >5%", "stable", "price up >5%"])
    tp["stock_out"] = np.where(tp["availability_t"] < 0.999, "stock-out (availability<1)", "fully available")
    tp["event"] = np.select([tp["shops_closed"] > 0, tp["holiday"] > 0,
                             (tp["closed_next1"] > 0) | (tp["closed_next2"] > 0) | (tp["hol_next1"] > 0)],
                            ["shops closed", "holiday", "1-2 days before holiday/closure"], "normal day")
    tp["weekday"] = tp[C.DATE].dt.day_name().str[:3]
    tp["month"] = tp[C.DATE].dt.strftime("%Y-%m")
    return tp


def series_clusters(tp: pd.DataFrame, k_max: int = 10) -> pd.Series:
    """K-means clustering (k-means++ initialisation) of the evaluated series by their DEVELOPMENT-period
    demand profile; the number of clusters K is chosen with the elbow method on the within-cluster
    sum of squares (WCSS / inertia).  Returns a cluster label per series id."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    p = load_protocol()
    dev = pq.read_table(FEATURE_FILE, pre_buffer=False, columns=["sid", C.DATE, "y", "max_discount"],
                        filters=[(C.DATE, "<", pd.Timestamp(p.test_start))]).to_pandas()
    dev = dev[dev["sid"].isin(tp["sid"].unique())]
    dev[C.DATE] = pd.to_datetime(dev[C.DATE])
    g = dev.groupby("sid")
    mean = g["y"].mean()
    prof = dev.assign(dow=dev[C.DATE].dt.dayofweek).pivot_table(index="sid", columns="dow", values="y", aggfunc="mean")
    prof = prof.div(prof.mean(axis=1), axis=0).fillna(1.0)
    prof.columns = [f"weekday_{d}" for d in prof.columns]
    span = (g[C.DATE].max() - g[C.DATE].min()).dt.days + 1
    D = pd.DataFrame({"log_mean_sales": np.log1p(mean), "cv": g["y"].std() / mean.clip(lower=1e-9),
                      "zero_share": g["y"].apply(lambda x: (x == 0).mean()),
                      "discount_share": g["max_discount"].apply(lambda x: (x > 0).mean()),
                      "listed_share": g.size() / span}).join(prof).fillna(0)
    Z = StandardScaler().fit_transform(D)
    wcss = []
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=C.SEED).fit(Z)
        wcss.append(float(km.inertia_))
    w = np.array(wcss)
    # elbow: the k after which adding a cluster stops reducing WCSS much (largest second difference)
    k_best = int(np.argmax(w[:-2] - 2 * w[1:-1] + w[2:]) + 2)
    km = KMeans(n_clusters=k_best, init="k-means++", n_init=10, random_state=C.SEED).fit(Z)
    lab = pd.Series(km.labels_, index=D.index)
    # name clusters by their level and volatility so the report can read them
    prof_c = D.assign(cluster=lab.values).groupby("cluster").mean()
    order = prof_c["log_mean_sales"].sort_values(ascending=False).index
    names = {c: f"C{i + 1}" for i, c in enumerate(order)}
    lab = lab.map(names)
    prof_c.index = prof_c.index.map(names)
    prof_c["n_series"] = lab.value_counts()
    prof_c["mean_sales"] = np.expm1(prof_c["log_mean_sales"])
    prof_c.sort_index().to_csv(C.RESULTS / "kmeans_cluster_profiles.csv")
    pd.DataFrame({"k": range(1, k_max + 1), "wcss": wcss}).to_csv(C.RESULTS / "kmeans_elbow.csv", index=False)
    (C.RESULTS / "kmeans_choice.json").write_text(json.dumps({"k": k_best, "features": list(D.columns)}, indent=2))
    pca2 = __import__("sklearn.decomposition", fromlist=["PCA"]).PCA(2, random_state=C.SEED).fit_transform(Z)
    pd.DataFrame({"sid": D.index, "cluster": lab.values, "pc1": pca2[:, 0], "pc2": pca2[:, 1]}).to_csv(
        C.RESULTS / "kmeans_series.csv", index=False)
    return lab


SEGMENTS = ["volume_decile", "volatility", "demand_cluster", "L1", "warehouse", "weekday", "event", "promotion",
            "stock_out", "history", "price_change", "month"]


def by_segment(tp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tot_y = tp["y"].sum()
    for seg in SEGMENTS:
        for val, g in tp.groupby(seg, observed=True):
            y = g["y"].to_numpy(np.float64)
            base = {"segment": seg, "value": str(val), "n_rows": len(g), "share_of_demand": y.sum() / tot_y}
            for m in MODELS:
                e = g[m].to_numpy(np.float64) - y
                rows.append({**base, "model": m, "WAPE": np.abs(e).sum() / y.sum(), "bias": e.sum() / y.sum(),
                             "share_of_total_abs_error": np.abs(e).sum() / np.abs(tp[m] - tp["y"]).sum()})
    return pd.DataFrame(rows)


def error_tree(tp: pd.DataFrame, model: str) -> str:
    """A depth-3 regression tree that explains the RELATIVE absolute error with interpretable traits."""
    from sklearn.tree import DecisionTreeRegressor, export_text
    X = pd.DataFrame({
        "dev_mean_sales": tp["dev_mean"], "dev_cv": tp["dev_cv"], "history_days": tp["hist_len"],
        "discount": tp["max_discount"].fillna(0), "price_ratio_vs_14d": tp["price_ratio_lag14"].fillna(1),
        "availability_t": tp["availability_t"].fillna(1), "holiday": tp["holiday"],
        "closure_next_2d": ((tp["closed_next1"] + tp["closed_next2"]) > 0).astype(int),
        "dow": tp["dow"], "is_fresh_L1": tp["L1"].isin(["Fruit and vegetable", "Bakery", "Meat and fish"]).astype(int),
    }).fillna(0)
    rel = (tp[model] - tp["y"]).abs() / tp["scale"]
    t = DecisionTreeRegressor(max_depth=3, min_samples_split=10000, random_state=0)
    t.fit(X, rel, sample_weight=tp["scale"])
    return export_text(t, feature_names=list(X.columns), decimals=3)


def main():
    tp = load()
    tp["demand_cluster"] = tp["sid"].map(series_clusters(tp))
    best = pd.read_csv(C.RESULTS / "test_metrics.csv").sort_values("test_WAPE")
    best_model = best.iloc[0]["model"]
    seg = by_segment(tp)
    seg.to_csv(C.RESULTS / "errors_by_segment.csv", index=False)
    resid = pd.DataFrame({m: tp[m] - tp["y"] for m in MODELS})
    resid.corr().to_csv(C.RESULTS / "errors_model_corr.csv")
    # which model is closest, row by row
    absr = resid.abs()
    share = absr.idxmin(axis=1).value_counts(normalize=True).rename("share_of_rows_best").reset_index()
    share.columns = ["model", "share_of_rows_best"]
    share.to_csv(C.RESULTS / "errors_best_model_share.csv", index=False)
    # error concentration across series (best model)
    gs = tp.assign(ae=(tp[best_model] - tp["y"]).abs()).groupby(["sid", C.SERIES_ID, "name", "warehouse", "L1"],
                                                                  observed=True)
    ser = gs.agg(abs_error=("ae", "sum"), demand=("y", "sum"), days=("y", "size")).reset_index()
    ser["WAPE"] = ser["abs_error"] / ser["demand"]
    ser = ser.sort_values("abs_error", ascending=False)
    ser["cum_share_abs_error"] = ser["abs_error"].cumsum() / ser["abs_error"].sum()
    ser.head(50).to_csv(C.RESULTS / "errors_worst_series.csv", index=False)
    ser[["cum_share_abs_error"]].reset_index(drop=True).to_csv(C.RESULTS / "errors_cumulative_share.csv", index=False)
    n = len(ser)
    conc = {f"top_{p}pct_series_share_of_abs_error": float(ser["cum_share_abs_error"].iloc[max(int(n * p / 100) - 1, 0)])
            for p in (1, 5, 10, 20)}
    rules = error_tree(tp, best_model)
    (C.RESULTS / "errors_tree_rules.txt").write_text(f"Error tree for {best_model} (target: |error| / scale)\n\n{rules}")
    ens = tp[[m for m in MODELS if m not in BASELINES]].mean(axis=1)
    summary = {
        "best_model": best_model, "n_rows": int(len(tp)), "n_series": int(tp["sid"].nunique()),
        "concentration": conc,
        "oracle_best_of_models_WAPE": float(absr.min(axis=1).sum() / tp["y"].sum()),
        "simple_average_of_ML_models_WAPE": float((ens - tp["y"]).abs().sum() / tp["y"].sum()),
        "stockout_row_share": float((tp["stock_out"] != "fully available").mean()),
    }
    (C.RESULTS / "errors_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    piv = seg[seg["model"] == best_model].pivot_table(index=["segment", "value"], values=["WAPE", "bias", "share_of_demand"])
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
