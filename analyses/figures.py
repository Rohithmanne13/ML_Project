"""All benchmark / analysis figures (static PNGs for the report; the UI shows interactive versions).

Run:  python -m analyses.figures
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config as C
from src.models import MODEL_CLASSES
from src.plotstyle import (AQUA, BLUE, CAT, GREEN, MAGENTA, ORANGE, RED, SEQ, TEXT, TEXT2, VIOLET, YELLOW,
                           bar_highlight, plt, savefig)

R = C.RESULTS
F = C.FIGURES
MODELS = list(MODEL_CLASSES)
SHORT = {"Naive (lag 14)": "Naive lag-14", "Seasonal mean (same weekday)": "Seasonal mean",
         "Linear regression (no PCA)": "Linear regr.", "PCA + Linear regression": "PCA + LR",
         "Ridge regression": "Ridge", "LASSO regression": "LASSO", "Gradient Boosting": "Grad. Boosting",
         "Linear regression": "Linear/PCR"}


def s(m):
    return SHORT.get(m, m)


DIVERGING = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
    "div", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#b3202a"])
SEQ_CMAP = plt.matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)


def annotate_heatmap(ax, M, fmt="{:.3f}", thresh=None):
    vmax = np.nanmax(np.abs(M)) if thresh is None else thresh
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7.5,
                        color="white" if abs(M[i, j]) > 0.6 * vmax else TEXT)


# =========================================================================== benchmark
def benchmark():
    out = F / "benchmark"
    met = pd.read_csv(R / "test_metrics.csv").sort_values("test_WAPE")
    best = met.iloc[0]["model"]
    # 1. test WAPE with CI
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bar_highlight(ax, [s(m) for m in met["model"]], met["test_WAPE"].values, highlight=[s(best)])
    ax.errorbar(met["test_WAPE"].values, range(len(met)),
                xerr=[met["test_WAPE"] - met["test_WAPE_CI95_low"], met["test_WAPE_CI95_high"] - met["test_WAPE"]],
                fmt="none", ecolor=TEXT2, capsize=2, lw=1)
    ax.set_xlabel("test WAPE (lower is better); whiskers = 95% series-bootstrap CI")
    ax.set_title("Model benchmark on the test window (q-independent forecast accuracy)")
    savefig(fig, out / "bm_01_test_wape.png")
    # 2. validation vs test
    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = np.arange(len(met))
    ax.hlines(y, met["val_WAPE"], met["test_WAPE"], color="#bdbdbd", lw=1.5)
    ax.plot(met["val_WAPE"], y, "o", color="#9dc8f7", ms=7, label="validation (2023-08-28 → 2024-01-14)")
    ax.plot(met["test_WAPE"], y, "o", color=BLUE, ms=7, label="test (2024-01-15 → 2024-06-02)")
    ax.set_yticks(y, [s(m) for m in met["model"]]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right"); ax.set_xlabel("WAPE")
    ax.set_title("Validation vs test WAPE: the ranking is stable")
    savefig(fig, out / "bm_02_val_vs_test.png")
    # 3. NSC per policy
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for k, (col, lab, c) in enumerate((("NSC_P0", "P0  q = ŷ", BLUE), ("NSC_P1", "P1  q = m·ŷ (safety margin)", AQUA),
                                       ("NSC_P1s", "P1s  q = m_L1·ŷ (margin per category)", YELLOW))):
        ax.plot(met[col], y + (k - 1) * 0.18, "o", color=c, ms=6, label=lab)
    ax.set_yticks(y, [s(m) for m in met["model"]]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"NSC (c_u = {C.C_UNDER:g}, c_o = {C.C_OVER:g}); lower is better")
    ax.set_title("Stocking cost: forecast quality AND the safety margin matter")
    ax.legend(loc="lower right", fontsize=8.5)
    savefig(fig, out / "bm_03_nsc_policies.png")
    # 4. NSC vs cost ratio for the best model
    nb = pd.read_csv(R / "test_nsc_by_cost.csv")
    lg = nb[nb["model"] == best]
    order = ["1:2", "1:1", "2:1", "3:1", "4:1"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for i, pol in enumerate(["P0 q=y_hat", "P1 q=m*y_hat", "P1s q=m_L1*y_hat"]):
        d = lg[lg["policy"] == pol].set_index("cost_ratio").reindex(order)
        axes[0].plot(order, d["NSC"], "o-", color=[BLUE, AQUA, YELLOW][i], label=pol, ms=5)
        axes[1].plot(d["overstock_rate"], d["fill_rate"], "o-", color=[BLUE, AQUA, YELLOW][i], ms=5, label=pol)
    axes[0].set_xlabel("cost ratio c_u : c_o  (lost sale : unsold unit)")
    axes[0].set_ylabel("NSC"); axes[0].set_title(f"{s(best)}: NSC by cost ratio and policy"); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("overstock rate (unsold units / demand)"); axes[1].set_ylabel("fill rate")
    axes[1].set_title("Service vs waste: the margin grows with c_u / c_o"); axes[1].legend(fontsize=8)
    savefig(fig, out / "bm_04_nsc_by_cost_ratio.png")
    # 5. predicted vs actual (2-D histogram = density of points), best vs baseline
    tp = pd.read_parquet(R / "test_predictions.parquet")
    tp = tp[tp["eval"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, m in zip(axes, [best, "Seasonal mean (same weekday)"]):
        hb = ax.hexbin(np.log10(tp["y"] + 1), np.log10(tp[m] + 1), gridsize=70, bins="log", cmap=SEQ_CMAP,
                       mincnt=1)
        lim = np.log10(tp["y"].max() + 1)
        ax.plot([0, lim], [0, lim], color=ORANGE, lw=1.2)
        ax.set_xlabel("actual, log10(units + 1)"); ax.set_ylabel("predicted, log10(units + 1)")
        ax.set_title(f"{s(m)}: predicted vs actual (test)")
    fig.colorbar(hb, ax=axes, shrink=0.8, label="number of rows (log scale)")
    savefig(fig, out / "bm_05_pred_vs_actual.png")
    # 6. weekly WAPE over the test window
    top = met["model"].tolist()[:3] + ["Seasonal mean (same weekday)"]
    wk = tp.assign(week=pd.to_datetime(tp[C.DATE]).dt.to_period("W").dt.start_time)
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, m in enumerate(top):
        g = wk.assign(ae=(wk[m] - wk["y"]).abs()).groupby("week")[["ae", "y"]].sum()
        ax.plot(g.index, g["ae"] / g["y"], color=CAT[i], lw=1.8, label=s(m), marker="o", ms=3)
    ax.set_ylabel("weekly WAPE"); ax.legend(ncol=4, fontsize=8.5)
    ax.set_title("Accuracy through the test window (peaks = Easter and spring public holidays)")
    savefig(fig, out / "bm_06_weekly_wape.png")
    # 7. example series
    ser = tp.groupby("sid").agg(y=("y", "mean"), n=("y", "size"), name=("name", "first"), wh=("warehouse", "first"))
    ser = ser[ser["n"] > 100].sort_values("y")
    picks = [ser.index[int(len(ser) * q)] for q in (0.98, 0.75, 0.5, 0.2)]
    vp_m = json.loads((R / "policy_multipliers.json").read_text())[best][f"{C.C_UNDER:g}:{C.C_OVER:g}"]["global"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    for ax, sid in zip(axes.ravel(), picks):
        d = tp[tp["sid"] == sid].sort_values(C.DATE)
        dt = pd.to_datetime(d[C.DATE])
        ax.plot(dt, d["y"], color=TEXT, lw=1.4, label="actual")
        ax.plot(dt, d[best], color=BLUE, lw=1.4, label=f"ŷ {s(best)}")
        ax.plot(dt, d["Seasonal mean (same weekday)"], color=MAGENTA, lw=1.1, label="ŷ seasonal mean")
        ax.plot(dt, d[best] * vp_m, color=ORANGE, lw=1.4, ls="--", label=f"q = {vp_m:.2f}·ŷ")
        ax.set_title(f"{ser.loc[sid, 'name']} @ {ser.loc[sid, 'wh']} (mean {ser.loc[sid, 'y']:.0f}/day)", fontsize=10)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Example test-window forecasts and stock levels (high → low volume)", fontweight="bold")
    savefig(fig, out / "bm_07_example_series.png")
    # 8. validation curves of the boosting models
    bc = json.loads((R / "best_configs.json").read_text())
    boost = [m for m in ("AdaBoost", "Gradient Boosting", "XGBoost") if bc.get(m, {}).get("val_curve")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, m in zip(axes.ravel(), boost):
        cv = np.array(bc[m]["val_curve"], dtype=float)
        ax.plot(cv[:, 0], cv[:, 1], color=BLUE, lw=1.6)
        ax.axvline(bc[m]["best_iteration"], color=ORANGE, lw=1.2, ls="--")
        ax.set_title(f"{s(m)}: best iteration {bc[m]['best_iteration']}", fontsize=10)
        ax.set_xlabel("boosting iterations")
        ax.set_ylabel("val WAPE" if m in ("AdaBoost", "Gradient Boosting") else "val MAE (∝ WAPE)")
    for ax in axes.ravel()[len(boost):]:
        ax.axis("off")
    fig.suptitle("Early stopping using the validation error: number of boosting stages", fontweight="bold")
    savefig(fig, out / "bm_08_boosting_validation_curves.png")


# =========================================================================== ablation
def ablation():
    f = R / "ablation.csv"
    if not f.exists():
        return
    out = F / "ablation"
    ab = pd.read_csv(f)
    order = [m for m in ["Linear regression", "Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting",
                         "XGBoost"] if m in ab["model"].unique()]
    full = ab[ab["config"] == "full"].set_index("model")["val_WAPE"]
    logo = ab[ab["type"] == "leave-one-group-out"].copy()
    if len(logo):
        logo["delta"] = logo["val_WAPE"] - logo["model"].map(full)
        piv = logo.pivot_table(index="config", columns="model", values="delta")[order]
        fig, ax = plt.subplots(figsize=(12, 4.8))
        lim = np.nanmax(np.abs(piv.values))
        im = ax.imshow(piv.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(order)), [s(m) for m in order], rotation=25, ha="right")
        ax.set_yticks(range(len(piv)), piv.index); ax.grid(False)
        annotate_heatmap(ax, piv.values, "{:+.3f}", lim)
        fig.colorbar(im, ax=ax, label="Δ validation WAPE when the group is removed")
        ax.set_title("Leave-one-group-out ablation (red = removing the group hurts = the group is useful)")
        savefig(fig, out / "ab_01_leave_one_group_out.png")
    fw = ab[ab["type"] == "forward"]
    if len(fw):
        piv = fw.pivot_table(index="config", columns="model", values="val_WAPE")[order]
        piv = piv.loc[sorted(piv.index, key=len)]
        piv.loc["forward: ... + hierarchy (= full)"] = full[order]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        im = ax.imshow(piv.values, cmap=SEQ_CMAP.reversed(), aspect="auto")
        ax.set_xticks(range(len(order)), [s(m) for m in order], rotation=25, ha="right")
        ax.set_yticks(range(len(piv)), [i.replace("forward: ", "") for i in piv.index], fontsize=8); ax.grid(False)
        annotate_heatmap(ax, piv.values, "{:.3f}", np.nanmax(piv.values))
        fig.colorbar(im, ax=ax, label="validation WAPE")
        ax.set_title("Forward build-up: adding feature groups one at a time")
        savefig(fig, out / "ab_02_forward_build_up.png")
    # PCA k and top-k vs full: small multiples
    pc = ab[ab["config"].str.startswith("PCA k=")].copy()
    tk = ab[ab["config"].str.startswith("top-")].copy()
    if len(pc) or len(tk):
        pc["k"] = pc["config"].str.extract(r"k=(\d+)").astype(int)
        tk["k"] = tk["config"].str.extract(r"top-(\d+)").astype(int)
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
        for ax, m in zip(axes.ravel(), order):
            a = pc[pc["model"] == m].sort_values("k")
            b = tk[tk["model"] == m].sort_values("k")
            ax.plot(a["k"], a["val_WAPE"], "o-", color=BLUE, ms=5, label="PCA: first k components")
            ax.plot(b["k"], b["val_WAPE"], "s-", color=AQUA, ms=5, label="top-k features (RF importance)")
            ls = ab[(ab["type"] == "feature selection (LASSO)") & (ab["model"] == m)]
            if len(ls):
                ax.plot(ls["n_features"], ls["val_WAPE"], "D", color=VIOLET, ms=7, label="LASSO-selected")
            if m in full:
                ax.axhline(full[m], color=ORANGE, lw=1.3, ls="--", label="all 117 features")
            ax.set_title(s(m), fontsize=10); ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40], [5, 10, 20, 40])
        axes[0, 0].legend(fontsize=7.5)
        fig.supxlabel("k (number of inputs)"); fig.supylabel("validation WAPE")
        fig.suptitle("Dimensionality reduction (PCA) vs feature selection (RF importance, LASSO) vs all features",
                     fontweight="bold")
        savefig(fig, out / "ab_03_pca_vs_selection.png")
    hz = ab[ab["type"] == "lead time (horizon)"].copy()
    if len(hz):
        hz["h"] = hz["config"].str.extract(r"h=(\d+)").astype(int)
        piv = hz.pivot_table(index="model", columns="h", values="val_WAPE").loc[order]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.axvspan(0, 13.5, color="#fdecea", zorder=0)
        ax.text(7, 1.0, "invalid for the task (h < 14)", transform=ax.get_xaxis_transform(), ha="center",
                va="top", color=RED, fontsize=9)
        for m in order:
            ax.plot(piv.columns, piv.loc[m], "o-", color={"XGBoost": BLUE, "Random Forest": GREEN,
                                                            "Decision Tree": VIOLET}.get(m, "#9dc8f7"), lw=1.5, ms=4)
            ax.text(piv.columns[-1] + 0.5, piv.loc[m].iloc[-1], s(m), fontsize=7.5, va="center", color=TEXT2)
        ax.axvline(14, color=RED, ls="--", lw=1.2)
        ax.set_xlabel("lead time h: information available up to day t − h"); ax.set_ylabel("validation WAPE")
        ax.set_xlim(0, 33)
        ax.set_title("The price of the 14-day rule: accuracy vs information lead time")
        savefig(fig, out / "ab_04_lead_time.png")
    fi = R / "feature_importance.csv"
    if fi.exists():
        p = pd.read_csv(fi)
        fe = p[p["level"] == "feature"].sort_values("importance", ascending=False).head(25)
        gr = p[p["level"] == "group"].sort_values("importance", ascending=False)
        fig, axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1.4, 1]})
        bar_highlight(axes[0], fe["name"].tolist(), fe["importance"].values, fmt="{:.3f}")
        axes[0].set_title("Random Forest importance, top 25 features")
        axes[0].set_xlabel("share of the total squared-error reduction from splits on the feature")
        bar_highlight(axes[1], gr["name"].tolist(), gr["importance"].values, fmt="{:.3f}")
        axes[1].set_title("Importance summed by feature group")
        savefig(fig, out / "ab_05_feature_importance.png")


# =========================================================================== efficiency
def efficiency():
    out = F / "efficiency"
    ef = pd.read_csv(R / "efficiency_final.csv")
    met = pd.read_csv(R / "test_metrics.csv")[["model", "test_WAPE"]]
    ef = ef.merge(met, on="model")
    ml = ef[ef["train_rows"] > 0]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    size = np.clip(np.sqrt(ml["size_MB"]) * 25, 20, 900)
    ax.scatter(ml["fit_seconds"], ml["test_WAPE"], s=size, color=BLUE, alpha=0.55, edgecolor="white", lw=2)
    for _, r in ml.iterrows():
        ax.annotate(f"{s(r['model'])}\n{r['size_MB']:.1f} MB", (r["fit_seconds"], r["test_WAPE"]), fontsize=8,
                    xytext=(6, 4), textcoords="offset points", color=TEXT)
    for _, r in ef[ef["train_rows"] == 0].iterrows():
        ax.axhline(r["test_WAPE"], color="#bdbdbd", lw=1, ls=":")
        ax.text(ml["fit_seconds"].min(), r["test_WAPE"], f"  {s(r['model'])} (no training)", fontsize=8,
                color=TEXT2, va="bottom")
    ax.set_xscale("log"); ax.set_xlabel("training time on all development data, seconds (log)")
    ax.set_ylabel("test WAPE"); ax.set_title("Accuracy vs training cost (bubble area ∝ model size)")
    savefig(fig, out / "ef_01_accuracy_vs_cost.png")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    o = ml.sort_values("fit_seconds")
    for ax, col, lab in zip(axes, ["fit_seconds", "inference_seconds_per_100k", "size_MB"],
                            ["training time (s)", "inference time per 100k rows (s)", "model size (MB)"]):
        oo = ml.sort_values(col)
        bar_highlight(ax, [s(m) for m in oo["model"]], oo[col].values, fmt="{:.3g}")
        ax.set_xscale("log"); ax.set_title(lab)
    fig.suptitle("Computational cost of the final models (24-thread laptop CPU)", fontweight="bold")
    savefig(fig, out / "ef_02_costs.png")
    sc = R / "efficiency_scaling.csv"
    if sc.exists():
        d = pd.read_csv(sc)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for m, g in d.groupby("model"):
            g = g.sort_values("train_rows")
            hl = {"XGBoost": BLUE, "Random Forest": GREEN, "Decision Tree": VIOLET, "Gradient Boosting": AQUA}
            c = hl.get(m, "#9dc8f7")
            axes[0].plot(g["train_rows"], g["val_WAPE"], "o-", color=c, ms=4, lw=1.5)
            axes[0].text(g["train_rows"].iloc[-1] * 1.08, g["val_WAPE"].iloc[-1], s(m), fontsize=7.5, va="center",
                         color=TEXT2)
            axes[1].plot(g["train_rows"], g["fit_seconds"], "o-", color=c, ms=4, lw=1.5)
            axes[1].text(g["train_rows"].iloc[-1] * 1.08, g["fit_seconds"].iloc[-1], s(m), fontsize=7.5,
                         va="center", color=TEXT2)
        for ax in axes:
            ax.set_xscale("log"); ax.set_xlabel("training rows (log)")
        axes[1].set_yscale("log")
        axes[0].set_ylabel("validation WAPE"); axes[0].set_title("Validation WAPE vs number of training rows")
        axes[1].set_ylabel("training time, s (log)"); axes[1].set_title("Training time vs number of training rows")
        savefig(fig, out / "ef_03_scaling.png")
    th = R / "efficiency_threads.csv"
    if th.exists():
        t = pd.read_csv(th)
        piv = t.pivot_table(index="model", columns="threads", values="fit_seconds")
        fig, ax = plt.subplots(figsize=(9, 4))
        y = np.arange(len(piv))
        ax.barh(y - 0.18, piv.iloc[:, 0], height=0.35, color="#9dc8f7", label=f"{piv.columns[0]} thread")
        ax.barh(y + 0.18, piv.iloc[:, 1], height=0.35, color=BLUE, label=f"{piv.columns[1]} threads")
        for i, (a, b) in enumerate(zip(piv.iloc[:, 0], piv.iloc[:, 1])):
            ax.text(max(a, b), i, f"  speed-up ×{a / b:.1f}", va="center", fontsize=8.5, color=TEXT)
        ax.set_yticks(y, [s(m) for m in piv.index]); ax.grid(axis="y", visible=False)
        ax.set_xlabel("training time on all training rows (s)"); ax.legend()
        ax.set_title("Parallelism: 1 thread vs all cores")
        savefig(fig, out / "ef_04_threads.png")


# =========================================================================== errors
def errors():
    f = R / "errors_by_segment.csv"
    if not f.exists():
        return
    out = F / "errors"
    seg = pd.read_csv(f)
    met = pd.read_csv(R / "test_metrics.csv").sort_values("test_WAPE")
    best = met.iloc[0]["model"]
    show = [best, met.iloc[1]["model"], "Random Forest", "Seasonal mean (same weekday)"]
    show = list(dict.fromkeys(show))
    segs = ["volume_decile", "volatility", "demand_cluster", "L1", "event", "promotion", "stock_out", "history",
            "weekday"]
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    for ax, sg in zip(axes.ravel(), segs):
        d = seg[seg["segment"] == sg]
        vals = list(dict.fromkeys(d["value"]))
        x = np.arange(len(vals))
        w = 0.8 / len(show)
        for i, m in enumerate(show):
            dm = d[d["model"] == m].set_index("value").reindex(vals)
            ax.bar(x + (i - (len(show) - 1) / 2) * w, dm["WAPE"], width=w * 0.92, color=CAT[i], label=s(m))
        ax.set_xticks(x, vals, rotation=30, ha="right", fontsize=7.5)
        ax.set_title(sg.replace("_", " "), fontsize=10); ax.grid(axis="x", visible=False)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Test WAPE by segment: where are forecasts hard?", fontweight="bold")
    savefig(fig, out / "er_01_wape_by_segment.png")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, sg in zip(axes, ["volume_decile", "promotion", "event"]):
        d = seg[(seg["segment"] == sg) & (seg["model"].isin(show))]
        vals = list(dict.fromkeys(d["value"]))
        x = np.arange(len(vals))
        w = 0.8 / len(show)
        for i, m in enumerate(show):
            dm = d[d["model"] == m].set_index("value").reindex(vals)
            ax.bar(x + (i - (len(show) - 1) / 2) * w, dm["bias"], width=w * 0.92, color=CAT[i], label=s(m))
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(x, vals, rotation=30, ha="right", fontsize=8); ax.set_title(f"bias by {sg}")
    axes[0].legend(fontsize=8); axes[0].set_ylabel("Σ(ŷ − y) / Σy  (> 0 = over-forecast)")
    savefig(fig, out / "er_02_bias_by_segment.png")
    corr = pd.read_csv(R / "errors_model_corr.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap=SEQ_CMAP, vmin=corr.values.min(), vmax=1)
    ax.set_xticks(range(len(corr)), [s(m) for m in corr.columns], rotation=40, ha="right")
    ax.set_yticks(range(len(corr)), [s(m) for m in corr.index]); ax.grid(False)
    annotate_heatmap(ax, corr.values, "{:.2f}", 1.6)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation of test residuals between models")
    savefig(fig, out / "er_03_residual_correlation.png")
    lz = pd.read_csv(R / "errors_cumulative_share.csv")["cum_share_abs_error"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 5))
    xs = np.arange(1, len(lz) + 1) / len(lz)
    ax.plot(xs, lz, color=BLUE)
    ax.plot([0, 1], [0, 1], color="#bdbdbd", lw=1)
    for p_ in (0.01, 0.05, 0.2):
        i = max(int(len(lz) * p_) - 1, 0)
        ax.plot(xs[i], lz[i], "o", color=ORANGE)
        ax.text(xs[i] + 0.02, lz[i] - 0.04, f"top {p_:.0%} series → {lz[i]:.0%} of error", fontsize=8.5)
    ax.set_xlabel("share of series (sorted by absolute error)"); ax.set_ylabel("share of total absolute error")
    ax.set_title(f"Error concentration ({s(best)})")
    savefig(fig, out / "er_04_error_concentration.png")
    tp = pd.read_parquet(R / "test_predictions.parquet")
    tp = tp[tp["eval"]]
    worst = pd.read_csv(R / "errors_worst_series.csv").head(4)
    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    for ax, (_, r) in zip(axes.ravel(), worst.iterrows()):
        d = tp[tp["sid"] == r["sid"]].sort_values(C.DATE)
        dt = pd.to_datetime(d[C.DATE])
        ax.plot(dt, d["y"], color=TEXT, lw=1.3, label="actual")
        for i, m in enumerate(show[:3]):
            ax.plot(dt, d[m], color=CAT[i], lw=1.2, label=s(m))
        ax.set_title(f"{r['name']} @ {r['warehouse']}: WAPE {r['WAPE']:.2f}, {r['cum_share_abs_error']:.1%} cum. error",
                     fontsize=9.5)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("The four series with the largest absolute error: very high volume + sudden level shifts",
                 fontweight="bold")
    savefig(fig, out / "er_05_worst_series.png")
    rel = pd.DataFrame({s(m): ((tp[m] - tp["y"]) / tp["scale"]).clip(-3, 3) for m in met["model"]})
    fig, ax = plt.subplots(figsize=(11, 5))
    bp = ax.boxplot([rel[c] for c in rel.columns], labels=rel.columns, showfliers=False, patch_artist=True,
                    widths=0.6)
    for b in bp["boxes"]:
        b.set(facecolor="#cce3fd", edgecolor=BLUE)
    ax.axhline(0, color=ORANGE, lw=1)
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylabel("(ŷ − y) / scale  (clipped at ±3)")
    ax.set_title("Distribution of scaled residuals per model (box = middle 50% of residuals, line = median)")
    savefig(fig, out / "er_06_residual_distribution.png")
    if (R / "kmeans_elbow.csv").exists():
        el = pd.read_csv(R / "kmeans_elbow.csv")
        k = json.loads((R / "kmeans_choice.json").read_text())["k"]
        ks = pd.read_csv(R / "kmeans_series.csv")
        prof = pd.read_csv(R / "kmeans_cluster_profiles.csv", index_col=0)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
        axes[0].plot(el["k"], el["wcss"], "o-", color=BLUE)
        axes[0].plot(k, el.set_index("k").loc[k, "wcss"], "o", color=ORANGE, ms=10)
        axes[0].set_xlabel("number of clusters K"); axes[0].set_ylabel("within-cluster sum of squares (inertia)")
        axes[0].set_title(f"Elbow method → K = {k}")
        for i, (c, g) in enumerate(ks.groupby("cluster")):
            axes[1].scatter(g["pc1"], g["pc2"], s=5, alpha=0.5, color=CAT[i % 8], label=f"{c} (n={len(g)})")
        axes[1].legend(markerscale=3, fontsize=8); axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
        axes[1].set_title("Series clusters (K-means), shown on 2 principal components")
        d = seg[(seg["segment"] == "demand_cluster") & seg["model"].isin(show)]
        vals = sorted(d["value"].unique())
        x = np.arange(len(vals)); w = 0.8 / len(show)
        for i, m in enumerate(show):
            dm = d[d["model"] == m].set_index("value").reindex(vals)
            axes[2].bar(x + (i - (len(show) - 1) / 2) * w, dm["WAPE"], width=w * 0.92, color=CAT[i], label=s(m))
        axes[2].set_xticks(x, [f"{v}\n{prof.loc[v, 'mean_sales']:.0f}/day, CV {prof.loc[v, 'cv']:.2f}" for v in vals],
                           fontsize=7.5)
        axes[2].set_title("Test WAPE by demand cluster"); axes[2].legend(fontsize=7.5)
        savefig(fig, out / "er_07_kmeans_clusters.png")


def main():
    benchmark()
    ablation()
    efficiency()
    errors()
    print("figures written to", F)


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["benchmark", "ablation", "efficiency", "errors"]
    for p in parts:
        globals()[p]()
