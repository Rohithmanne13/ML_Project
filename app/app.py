"""Streamlit UI -- "How many should we stock?" (Rohlik, daily).

Integrated with the ML pipeline: it reads the protocol, the column audit, the saved
predictions of every model, the analyses, and it LOADS THE TRAINED MODELS to make live
predictions (what-if simulator) and live stocking decisions (cost sliders -> safety margin
re-chosen on the validation predictions).

Run from the project root:   streamlit run app/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.metrics import forecast_metrics, stocking_metrics  # noqa: E402
from src.policies import apply_segment_multipliers, fit_multiplier, fit_segment_multipliers  # noqa: E402

st.set_page_config(page_title="Stock Planner | Rohlik daily", page_icon="📦", layout="wide")

R = C.RESULTS
APP = R / "app"
FIG = C.FIGURES
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACTUAL = "#191919"
STOCK = "#f47230"           # q (stock) is always orange
MODEL_COLOR = {"XGBoost": CAT[0], "Gradient Boosting": CAT[2], "AdaBoost": CAT[3], "Random Forest": CAT[5],
               "Decision Tree": CAT[6], "Seasonal mean (same weekday)": CAT[4], "PCA + Linear regression": CAT[7]}
GREY = "#9c9c9c"
BASELINES = ["Naive (lag 14)", "Seasonal mean (same weekday)"]


def color_of(m):
    return MODEL_COLOR.get(m, GREY)


# =========================================================================== loaders (cached)
@st.cache_data
def jload(name):
    f = R / name
    return json.loads(f.read_text()) if f.exists() else None


@st.cache_data
def cload(name, **kw):
    f = R / name
    return pd.read_csv(f, **kw) if f.exists() else None


@st.cache_data
def series_table():
    return pd.read_parquet(APP / "series.parquet")


@st.cache_data
def history(sid: int):
    t = pq.read_table(APP / "history.parquet", pre_buffer=False, filters=[("sid", "=", sid)]).to_pandas()
    t[C.DATE] = pd.to_datetime(t[C.DATE])
    return t


@st.cache_data
def test_preds():
    df = pd.read_parquet(R / "test_predictions.parquet")
    df[C.DATE] = pd.to_datetime(df[C.DATE])
    return df


@st.cache_data
def val_preds():
    return pd.read_parquet(R / "val_predictions.parquet")


@st.cache_data
def future_preds():
    df = pd.read_parquet(R / "future_predictions.parquet")
    df[C.DATE] = pd.to_datetime(df[C.DATE])
    return df


@st.cache_data
def app_features(sid: int):
    t = pq.read_table(APP / "features.parquet", pre_buffer=False, filters=[("sid", "=", sid)]).to_pandas()
    t[C.DATE] = pd.to_datetime(t[C.DATE])
    return t


@st.cache_resource
def load_model(slug: str):
    return joblib.load(C.MODELS_DIR / "final" / f"{slug}.joblib")


def slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower()


@st.cache_data
def multipliers(model: str, cu: float, co: float):
    vp = val_preds()
    m = fit_multiplier(vp["y"], vp[model], cu, co)
    seg = fit_segment_multipliers(vp["y"], vp[model], vp["L1"], cu, co)
    return m, seg


def stock_q(df, model, policy, cu, co):
    """q for every row of df under the chosen policy (fitted on validation predictions)."""
    yhat = df[model].to_numpy(np.float64)
    if policy.startswith("P0"):
        return yhat, "q = y_hat"
    if policy.startswith("P1s"):
        _, seg = multipliers(model, cu, co)
        return apply_segment_multipliers(yhat, df["L1"], seg), "one multiplier per L1 category"
    m, _ = multipliers(model, cu, co)
    return np.clip(yhat * m, 0, None), f"q = {m:.3f} x y_hat"


def models_available():
    met = cload("test_metrics.csv")
    return met.sort_values("test_WAPE")["model"].tolist() if met is not None else []


def ready() -> bool:
    need = [R / "test_predictions.parquet", R / "test_metrics.csv", APP / "series.parquet"]
    miss = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
    if miss:
        st.error("Pipeline outputs missing: " + ", ".join(miss) + ".  Run `bash run_all.sh` first.")
        return False
    return True


def cost_controls(key: str):
    c1, c2, c3 = st.columns([1, 1, 2])
    cu = c1.number_input("Cost of 1 unit short (lost sale), c_u", 0.1, 20.0, float(C.C_UNDER), 0.1, key=f"cu{key}")
    co = c2.number_input("Cost of 1 unit over (waste), c_o", 0.1, 20.0, float(C.C_OVER), 0.1, key=f"co{key}")
    c3.markdown("The **safety margin m** is re-chosen on the *validation* window so that it minimises the "
                "stocking cost for these two costs (cost-function minimisation); the test window is never used.")
    return cu, co


POLICIES = ["P0  q = y_hat (always reported)", "P1  q = m × y_hat (safety margin chosen on validation)",
            "P1s q = m_L1 × y_hat (one safety margin per category)"]


def plot_layout(fig, title, height=380, ytitle=None):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      plot_bgcolor="white", legend=dict(orientation="h", y=-0.18), yaxis_title=ytitle)
    fig.update_xaxes(showgrid=False, linecolor="#bdbdbd")
    fig.update_yaxes(gridcolor="#e6e6e6", zeroline=False)
    return fig


def shade(fig, p):
    for name, a, b, col in (("validation", p["val_start"], p["val_end"], "rgba(244,114,48,0.08)"),
                            ("test", p["test_start"], p["test_end"], "rgba(37,125,224,0.08)")):
        fig.add_vrect(x0=pd.Timestamp(a), x1=pd.Timestamp(b) + pd.Timedelta(days=1), fillcolor=col, line_width=0,
                      annotation_text=name, annotation_position="top left", annotation_font_size=10)


def series_picker(key, only=None, default_label=None):
    ser = series_table()
    if only is not None:
        ser = ser[ser["sid"].isin(only)]
    c1, c2, c3 = st.columns([1, 1, 2])
    wh = c1.selectbox("Warehouse", ["All"] + sorted(ser["warehouse"].unique()), key=f"wh{key}")
    if wh != "All":
        ser = ser[ser["warehouse"] == wh]
    l1 = c2.selectbox("L1 category", ["All"] + sorted(ser["L1_category_name_en"].unique()), key=f"l1{key}")
    if l1 != "All":
        ser = ser[ser["L1_category_name_en"] == l1]
    ser = ser.sort_values("dev_mean_sales", ascending=False)
    labels = ser["label"].tolist()
    idx = labels.index(default_label) if default_label in labels else 0
    lab = c3.selectbox(f"Product @ warehouse ({len(labels):,} series, sorted by sales volume)", labels,
                       index=idx, key=f"s{key}")
    return ser[ser["label"] == lab].iloc[0]


# =========================================================================== batch input (CSV upload)
BATCH = "Batch (upload a CSV file)"
MAX_BATCH_ROWS = 5000
TRUE_WORDS, FALSE_WORDS = {"1", "true", "yes", "y"}, {"0", "false", "no", "n"}


def input_mode(key: str) -> bool:
    """Radio button at the top of a page; True when the user chose batch input."""
    return st.radio("Input", ["Single (pick below)", BATCH], horizontal=True, key=f"mode{key}") == BATCH


def read_upload(key: str, required: list[str], optional: list[str], template: pd.DataFrame, what: str):
    """File uploader + template download.  Returns the uploaded table (column names lower-cased and stripped), or
    None when nothing valid was uploaded; every problem is shown to the user instead of raising an error."""
    st.markdown(f"**Batch input** — one row per {what}. Required column(s): "
                + ", ".join(f"`{c}`" for c in required)
                + ("; optional: " + ", ".join(f"`{c}`" for c in optional) if optional else "")
                + f". At most {MAX_BATCH_ROWS:,} rows. Series ids are shown in every series label, e.g. "
                  "*Roll_11 @ Brno_1 (id 1032)*.")
    c1, c2 = st.columns([3, 1])
    up = c1.file_uploader("CSV file", type=["csv"], key=f"up{key}")
    c2.download_button("Download a template CSV", template.to_csv(index=False).encode(), mime="text/csv",
                       file_name=f"template_{key}.csv", key=f"tpl{key}", use_container_width=True)
    if up is None:
        return None
    try:
        df = pd.read_csv(up, dtype=str, keep_default_na=False)
    except Exception as e:                      # not a CSV, wrong encoding, ...
        st.error(f"The file could not be read as a CSV table: {e}")
        return None
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.apply(lambda col: col.str.strip())
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error("Missing required column(s): " + ", ".join(missing) + ". Found: " + ", ".join(df.columns) + ".")
        return None
    df = df[~(df[required] == "").all(axis=1)].reset_index(drop=True)          # ignore empty lines
    if df.empty:
        st.error("The file has no data rows.")
        return None
    if len(df) > MAX_BATCH_ROWS:
        st.error(f"The file has {len(df):,} rows; at most {MAX_BATCH_ROWS:,} are allowed.")
        return None
    return df


def resolve_ids(ids: pd.Series, allowed: set[int] | None = None, reason: str = "") -> tuple[pd.DataFrame, list[str]]:
    """Map uploaded series ids to the app's series table.  Returns (matched rows in upload order, problems)."""
    ser = series_table().assign(id=lambda d: d["id"].astype(str))
    by_id = ser.set_index("id")
    rows, problems, seen = [], [], set()
    for i, raw in enumerate(ids.astype(str), start=2):                 # row 1 of the file is the header
        key = raw.strip()
        if key.endswith(".0"):                                        # 1032.0 written by spreadsheet programs
            key = key[:-2]
        if key == "":
            problems.append(f"row {i}: empty id")
        elif key not in by_id.index:
            problems.append(f"row {i}: id {raw!r} is not one of the {len(ser)} series of the project subset")
        elif allowed is not None and int(by_id.loc[key, "sid"]) not in allowed:
            problems.append(f"row {i}: id {key} ({by_id.loc[key, 'label']}) {reason} "
                            f"[status: {by_id.loc[key, 'status']}]")
        elif key in seen:
            problems.append(f"row {i}: id {key} is listed twice; used once")
        else:
            seen.add(key)
            rows.append(by_id.loc[key])
    matched = pd.DataFrame(rows).reset_index(names="id") if rows else ser.iloc[0:0]
    return matched, problems


def show_problems(problems: list[str], n_ok: int, what: str) -> None:
    if problems:
        with st.expander(f"⚠️ {len(problems)} row(s) skipped — click to see why", expanded=n_ok == 0):
            st.markdown("\n".join(f"- {p}" for p in problems[:200]))
            if len(problems) > 200:
                st.markdown(f"- … and {len(problems) - 200} more")
    if n_ok:
        st.success(f"{n_ok:,} {what if n_ok != 1 else {'scenarios': 'scenario'}.get(what, what)} used from the file.")


def parse_flag(v: str):
    """'' -> None (keep the plan); 1/0, true/false, yes/no -> bool; anything else -> ValueError."""
    v = str(v).strip().lower()
    if v == "":
        return None
    if v in TRUE_WORDS:
        return True
    if v in FALSE_WORDS:
        return False
    raise ValueError(f"{v!r} is not 1/0, true/false or yes/no")


def parse_number(v: str, lo: float, hi: float, integer: bool = False):
    """'' -> None (keep the plan); otherwise a number within [lo, hi] (the ranges of the single-input sliders)."""
    v = str(v).strip().rstrip("%")
    if v == "":
        return None
    x = float(v)
    if not np.isfinite(x) or x < lo or x > hi:
        raise ValueError(f"{v} is outside the allowed range {lo:g} to {hi:g}")
    if integer:
        if x != int(x):
            raise ValueError(f"{v} is not a whole number")
        return int(x)
    return x


def example_ids(n: int, only=None) -> list[str]:
    ser = series_table()
    if only is not None:
        ser = ser[ser["sid"].isin(only)]
    return ser.sort_values("dev_mean_sales", ascending=False)["id"].astype(str).head(n).tolist()


# =========================================================================== pages
def page_overview():
    st.title("📦 How many should we stock?")
    st.markdown(
        "A machine-learning stock planner for the retailer **Rohlik**: for every **product at every "
        "warehouse** and every day *t*, it forecasts units sold (**ŷ**) and decides how many units to stock "
        "(**q**), using only information available at the **end of day t − 14** (the 14-day rule).  \n"
        "Dataset: `autogluon/fev_datasets`, config **`rohlik_sales_1D`** (daily); project subset: a stratified random "
        "sample of whole series (436 of 5,390 series, 403,490 series-days, full history each) for compute limits.")
    if not ready():
        return
    p = jload("protocol.json")
    met = cload("test_metrics.csv").sort_values("test_WAPE")
    best = met.iloc[0]
    base = met[met["model"] == "Seasonal mean (same weekday)"].iloc[0]
    s = p["summary"]["test"]
    k = st.columns(5)
    k[0].metric("Best model (test)", best["model"])
    k[1].metric("Test WAPE (best)", f"{best['test_WAPE']:.3f}",
                f"{(best['test_WAPE'] / base['test_WAPE'] - 1) * 100:+.1f}% vs seasonal baseline", delta_color="inverse")
    pol_cols = [c for c in ("NSC_P0", "NSC_P1", "NSC_P1s") if c in met.columns and pd.notna(best.get(c))]
    best_pol = min(pol_cols, key=lambda c: best[c])
    k[2].metric(f"NSC, q = ŷ (c_u={C.C_UNDER:g}, c_o={C.C_OVER:g})", f"{best['NSC_P0']:.3f}")
    k[3].metric(f"NSC, best policy ({best_pol[4:]})", f"{best[best_pol]:.3f}",
                f"{(best[best_pol] / best['NSC_P0'] - 1) * 100:+.1f}% vs q = ŷ", delta_color="inverse")
    k[4].metric("Evaluated series / rows", f"{s['n_series_evaluated']:,} / {s['n_evaluated_test_rows']:,}")

    c1, c2 = st.columns([1, 1.3])
    pr = p["protocol"]
    c1.subheader("Hold-out protocol")
    c1.table(pd.DataFrame({
        "item": ["D (days in timeline)", "n_test = round(0.10 × D)", "Test window", "Validation window",
                 "Training window", "Series in dataset", "Evaluated series", "Excluded series (no valid dev obs)",
                 "Series with no test rows", "Evaluated test rows"],
        "value": [pr["D"], f"{pr['n_test']}  (round({0.1 * pr['D']:.1f}))", f"{pr['test_start']} → {pr['test_end']}",
                  f"{pr['val_start']} → {pr['val_end']}", f"{pr['train_start']} → {pr['train_end']}",
                  f"{p['summary']['n_series_total']:,}", f"{s['n_series_evaluated']:,}",
                  f"{s['n_series_excluded_no_valid_dev_obs']:,}", f"{s['n_series_without_any_valid_test_row']:,}",
                  f"{s['n_evaluated_test_rows']:,}"]}).set_index("item"))
    c2.subheader("Pipeline")
    c2.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef5fd", color="#257de0", fontsize=10];
 raw [label="HF parquet\\nrohlik_sales_1D"]; clean [label="long format\\n+ cleaning"];
 prot [label="protocol\\nD, n_test, splits"]; feat [label="117 features\\nshift(14) first"];
 leak [label="leakage test\\n0 / 118 changed", fillcolor="#e9f7ef", color="#008a17"];
 tune [label="tune on\\nvalidation"]; final [label="refit on dev\\nONE test run"];
 pol [label="stock q\\n(safety margin)"]; ui [label="this UI", fillcolor="#fff1e8", color="#f47230"];
 raw->clean->prot->feat->tune->final->pol->ui; feat->leak; }""")
    fig = go.Figure()
    m2 = met.sort_values("test_WAPE", ascending=False)
    fig.add_bar(y=m2["model"], x=m2["test_WAPE"], orientation="h",
                marker_color=[STOCK if m == best["model"] else CAT[0] for m in m2["model"]],
                error_x=dict(type="data", symmetric=False,
                             array=m2["test_WAPE_CI95_high"] - m2["test_WAPE"],
                             arrayminus=m2["test_WAPE"] - m2["test_WAPE_CI95_low"], color="#666"),
                text=[f"{v:.3f}" for v in m2["test_WAPE"]], textposition="outside",
                hovertemplate="%{y}: WAPE %{x:.4f}<extra></extra>")
    st.plotly_chart(plot_layout(fig, "Test WAPE by model (lower is better; bars = 95% series-bootstrap CI)",
                                height=460), use_container_width=True)


def page_data():
    st.title("🔍 Data explorer")
    if not ready():
        return
    p = jload("protocol.json")["protocol"]
    if input_mode("data"):
        data_batch()
        return
    row = series_picker("data")
    h = history(int(row["sid"]))
    c = st.columns(6)
    c[0].metric("Series status", row["status"].split(" (")[0])
    c[1].metric("Listed days", f"{int(row['n_valid_days']):,}")
    c[2].metric("Mean daily sales (dev)", f"{row['dev_mean_sales']:.1f}" if pd.notna(row["dev_mean_sales"]) else "-")
    c[3].metric("First day", str(pd.Timestamp(row["first_date"]).date()))
    c[4].metric("Last day", str(pd.Timestamp(row["last_date"]).date()))
    c[5].metric("Category", row["L2_category_name_en"])
    fig = go.Figure()
    fig.add_scatter(x=h[C.DATE], y=h[C.TARGET], mode="lines", line=dict(color=CAT[0], width=1.3), name="units sold",
                    connectgaps=False)
    shade(fig, p)
    st.plotly_chart(plot_layout(fig, "Units sold per day (gaps = product not listed)", ytitle="units"),
                    use_container_width=True)
    c1, c2 = st.columns(2)
    f2 = go.Figure()
    f2.add_scatter(x=h[C.DATE], y=h["sell_price_main"], mode="lines", line=dict(color=CAT[5], width=1.3), name="price")
    c1.plotly_chart(plot_layout(f2, "Planned selling price (known in advance)", 300), use_container_width=True)
    f3 = go.Figure()
    f3.add_scatter(x=h[C.DATE], y=h["max_discount"] * 100, mode="lines", line=dict(color=CAT[6], width=1.3),
                   name="discount %")
    c2.plotly_chart(plot_layout(f3, "Maximum planned discount, % (known in advance)", 300), use_container_width=True)

    t1, t2, t3, t4 = st.tabs(["EDA figures", "Column audit (PDF §5)", "Feature catalogue (117)", "Cleaning log"])
    with t1:
        caps = {
            "eda_01_timeline_splits": "Total daily sales and number of listed series, with the validation/test windows.",
            "eda_02_composition": "How the series are split across warehouses and L1 categories.",
            "eda_03_coverage": "When series start/end, and how many days a product is not listed.",
            "eda_04_target_distribution": "Sales are strongly right-skewed (hence WAPE, and a scaled target).",
            "eda_05_warehouse_trends": "Weekly sales per warehouse: growth, seasonality, level shifts.",
            "eda_06_seasonality": "Weekly and yearly patterns of sales relative to each series' mean.",
            "eda_07_events_promotions_availability": "Calendar events, discounts and stock-outs move sales.",
            "eda_08_total_orders": "total_orders is realised daily -> treated as outcome-like (lag >= 14).",
            "eda_09_autocorrelation": "Weekly autocorrelation survives beyond the 14-day boundary.",
            "eda_10_feature_correlation": "Features most correlated (Pearson, log scale) with sales.",
            "eda_11_pca": "PCA: explained variance and the first two components.",
        }
        for f in sorted((FIG / "eda").glob("*.png")):
            st.image(str(f), caption=caps.get(f.stem, f.stem), use_container_width=True)
    with t2:
        st.dataframe(cload("column_audit.csv"), use_container_width=True, hide_index=True)
    with t3:
        st.dataframe(cload("feature_catalog.csv"), use_container_width=True, hide_index=True, height=500)
    with t4:
        st.json(jload("cleaning_log.json"))


def data_batch():
    """Data explorer, batch: a summary of every uploaded series + their full daily history as one CSV."""
    tpl = pd.DataFrame({"id": example_ids(3)})
    up = read_upload("data", ["id"], [], tpl, "series")
    if up is None:
        return
    found, problems = resolve_ids(up["id"])
    show_problems(problems, len(found), "series")
    if found.empty:
        return
    summary = found[["id", "name", "warehouse", "L1_category_name_en", "L2_category_name_en", "status",
                     "n_valid_days", "dev_mean_sales", "first_date", "last_date"]].rename(columns={
        "L1_category_name_en": "L1 category", "L2_category_name_en": "L2 category", "n_valid_days": "listed days",
        "dev_mean_sales": "mean daily sales (development)", "first_date": "first day", "last_date": "last day"})
    st.dataframe(summary.style.format({"mean daily sales (development)": "{:.1f}"}), use_container_width=True,
                 hide_index=True)
    hist = pq.read_table(APP / "history.parquet", pre_buffer=False,
                         filters=[("sid", "in", found["sid"].astype(int).tolist())]).to_pandas()
    hist = hist.merge(found[["sid", "id", "name", "warehouse"]], on="sid").drop(columns="sid")
    hist = hist[["id", "name", "warehouse"] + [c for c in hist.columns if c not in ("id", "name", "warehouse")]]
    hist = hist.sort_values(["id", C.DATE])
    c1, c2 = st.columns(2)
    c1.download_button("Download the summary (CSV)", summary.to_csv(index=False).encode(),
                       file_name="series_summary.csv", mime="text/csv")
    c2.download_button(f"Download the daily history of these series ({len(hist):,} rows, CSV)",
                       hist.to_csv(index=False).encode(), file_name="series_history.csv", mime="text/csv")
    tot = hist.groupby(C.DATE)[C.TARGET].sum(min_count=1).reset_index()
    tot[C.DATE] = pd.to_datetime(tot[C.DATE])
    fig = go.Figure()
    fig.add_scatter(x=tot[C.DATE], y=tot[C.TARGET], mode="lines", line=dict(color=CAT[0], width=1.3),
                    name="units sold")
    shade(fig, jload("protocol.json")["protocol"])
    st.plotly_chart(plot_layout(fig, f"Total units sold per day of the {len(found)} uploaded series", ytitle="units"),
                    use_container_width=True)


def page_forecast():
    st.title("📈 Forecast & stock: test-window backtest")
    st.caption("Every forecast below was produced once, by models refitted on development data; the decision for "
               "day t uses only information available at the end of day t − 14.")
    if not ready():
        return
    tp = test_preds()
    p = jload("protocol.json")["protocol"]
    models = models_available()
    evaluated = tp.loc[tp["eval"], "sid"].unique()
    batch = input_mode("fc")
    row = None if batch else series_picker("fc", only=evaluated)
    c1, c2 = st.columns([2, 1])
    sel = c1.multiselect("Models to show (max 4)", models, default=[models[0], "Seasonal mean (same weekday)"],
                         max_selections=4)
    stock_model = c2.selectbox("Model used for the stocking decision q", models, index=0)
    cu, co = cost_controls("fc")
    policy = st.radio("Stocking policy", POLICIES, index=1, horizontal=True)
    q_all, desc = stock_q(tp, stock_model, policy, cu, co)
    tp = tp.assign(q=q_all)
    if batch:
        forecast_batch(tp, set(int(s) for s in evaluated), sel, stock_model, policy, desc, cu, co)
        return
    d = tp[tp["sid"] == row["sid"]].sort_values(C.DATE)
    h = history(int(row["sid"]))
    h = h[h[C.DATE] >= pd.Timestamp(p["test_start"]) - pd.Timedelta(days=56)]
    fig = go.Figure()
    fig.add_scatter(x=h[C.DATE], y=h[C.TARGET], name="actual units sold", line=dict(color=ACTUAL, width=1.6))
    for m in sel:
        fig.add_scatter(x=d[C.DATE], y=d[m], name=f"ŷ {m}", line=dict(color=color_of(m), width=1.6))
    fig.add_scatter(x=d[C.DATE], y=d["q"], name=f"q stocked ({stock_model}, {policy.split()[0]})",
                    line=dict(color=STOCK, width=2, dash="dash"))
    fig.add_vline(x=pd.Timestamp(p["test_start"]), line_color="#bdbdbd")
    st.plotly_chart(plot_layout(fig, f"{row['label']}: actual vs forecast vs stock ({desc})", 430, "units"),
                    use_container_width=True)
    de = d[d["eval"]]
    rows = []
    for m in models:
        fm = forecast_metrics(de["y"], de[m])
        rows.append({"model": m, "WAPE": fm["WAPE"], "bias": fm["Bias"], "MAE": fm["MAE"],
                     "NSC (q=ŷ)": stocking_metrics(de["y"], de[m], cu, co)["NSC"]})
    sm = stocking_metrics(de["y"], de["q"], cu, co)
    st.markdown(f"**This series, chosen policy:** NSC **{sm['NSC']:.3f}**, fill rate **{sm['fill_rate']:.1%}**, "
                f"overstock **{sm['overstock_rate']:.1%}** of demand.")
    st.dataframe(pd.DataFrame(rows).style.format({"WAPE": "{:.3f}", "bias": "{:+.3f}", "MAE": "{:.2f}",
                                                  "NSC (q=ŷ)": "{:.3f}"}).highlight_min(subset=["WAPE"],
                                                                                         color="#fde3d4"),
                 use_container_width=True, hide_index=True)
    st.subheader("All evaluated series: chosen model and policy")
    ev = tp[tp["eval"]]
    a = stocking_metrics(ev["y"], ev["q"], cu, co)
    b = stocking_metrics(ev["y"], ev[stock_model], cu, co)
    k = st.columns(5)
    k[0].metric("NSC (chosen policy)", f"{a['NSC']:.4f}", f"{(a['NSC'] / b['NSC'] - 1) * 100:+.1f}% vs q = ŷ",
                delta_color="inverse")
    k[1].metric("NSC (q = ŷ)", f"{b['NSC']:.4f}")
    k[2].metric("Fill rate", f"{a['fill_rate']:.1%}", f"{(a['fill_rate'] - b['fill_rate']) * 100:+.1f} pp")
    k[3].metric("Overstock (unsold / demand)", f"{a['overstock_rate']:.1%}",
                f"{(a['overstock_rate'] - b['overstock_rate']) * 100:+.1f} pp", delta_color="inverse")
    k[4].metric("Units short / units over", f"{np.clip(ev['y'] - ev['q'], 0, None).sum() / 1e6:.2f}M / "
                                            f"{np.clip(ev['q'] - ev['y'], 0, None).sum() / 1e6:.2f}M")


def forecast_batch(tp, evaluated: set[int], sel, stock_model, policy, desc, cu, co):
    """Forecast & stock, batch: test-window results for every uploaded series + all their rows as one CSV."""
    tpl = pd.DataFrame({"id": example_ids(3, only=evaluated)})
    up = read_upload("fc", ["id"], [], tpl, "series")
    if up is None:
        return
    found, problems = resolve_ids(up["id"], evaluated, "has no evaluated test-window rows, so there is nothing "
                                                       "to backtest")
    show_problems(problems, len(found), "series")
    if found.empty:
        return
    d = tp[tp["sid"].isin(found["sid"].astype(int))]
    rows = []
    for _, s in found.iterrows():
        de = d[(d["sid"] == int(s["sid"])) & d["eval"]]
        fm = forecast_metrics(de["y"], de[stock_model])
        sm, s0 = stocking_metrics(de["y"], de["q"], cu, co), stocking_metrics(de["y"], de[stock_model], cu, co)
        rows.append({"id": s["id"], "series": s["label"], "test days": len(de), f"WAPE ({stock_model})": fm["WAPE"],
                     "bias": fm["Bias"], "NSC q = ŷ": s0["NSC"], "NSC chosen policy": sm["NSC"],
                     "fill rate": sm["fill_rate"], "overstock": sm["overstock_rate"]})
    res = pd.DataFrame(rows)
    ev = d[d["eval"]]
    a, b = stocking_metrics(ev["y"], ev["q"], cu, co), stocking_metrics(ev["y"], ev[stock_model], cu, co)
    k = st.columns(4)
    k[0].metric(f"WAPE of {stock_model}, uploaded series", f"{forecast_metrics(ev['y'], ev[stock_model])['WAPE']:.3f}")
    k[1].metric("NSC (chosen policy)", f"{a['NSC']:.4f}", f"{(a['NSC'] / b['NSC'] - 1) * 100:+.1f}% vs q = ŷ",
                delta_color="inverse")
    k[2].metric("Fill rate", f"{a['fill_rate']:.1%}")
    k[3].metric("Overstock (unsold / demand)", f"{a['overstock_rate']:.1%}")
    st.caption(f"Stocking decision: {stock_model}, {policy.split()[0]} ({desc}), c_u = {cu:g}, c_o = {co:g}.")
    st.dataframe(res.style.format({f"WAPE ({stock_model})": "{:.3f}", "bias": "{:+.3f}", "NSC q = ŷ": "{:.3f}",
                                   "NSC chosen policy": "{:.3f}", "fill rate": "{:.1%}", "overstock": "{:.1%}"}),
                 use_container_width=True, hide_index=True)
    models = list(dict.fromkeys(sel + [stock_model]))
    out = d[[C.DATE, "id", "name", "warehouse", "eval", "y"] + models + ["q"]].rename(
        columns={"y": "actual_units", "q": f"q_stock ({stock_model}, {policy.split()[0]})", "eval": "evaluated_row",
                 **{m: f"y_hat ({m})" for m in models}}).sort_values(["id", C.DATE])
    c1, c2 = st.columns(2)
    c1.download_button("Download the per-series results (CSV)", res.to_csv(index=False).encode(),
                       file_name="backtest_per_series.csv", mime="text/csv")
    c2.download_button(f"Download every test-window row of these series ({len(out):,} rows, CSV)",
                       out.to_csv(index=False).encode(), file_name="backtest_rows.csv", mime="text/csv")


def page_leaderboard():
    st.title("🏆 Model benchmark")
    if not ready():
        return
    met = cload("test_metrics.csv").sort_values("test_WAPE")
    show = met[["model", "val_WAPE", "test_WAPE", "test_WAPE_CI95_low", "test_WAPE_CI95_high", "test_MAE",
                "test_RMSE", "test_Bias", "NSC_P0", "NSC_P1", "NSC_P1s", "fill_rate_P0", "fill_rate_P1",
                "multiplier_m"]].copy()
    st.caption(f"Test window, evaluated rows only. NSC uses c_u = {C.C_UNDER:g}, c_o = {C.C_OVER:g} (primary "
               "assumption; other ratios below). P0 = q = ŷ, P1 = safety margin m chosen on validation, "
               "P1s = one safety margin per category.")
    st.dataframe(show.style.format(precision=4).highlight_min(subset=["test_WAPE", "NSC_P0"], color="#fde3d4"),
                 use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    m2 = met.sort_values("test_WAPE", ascending=False)
    f = go.Figure()
    f.add_bar(y=m2["model"], x=m2["val_WAPE"], name="validation", orientation="h", marker_color="#9dc8f7")
    f.add_bar(y=m2["model"], x=m2["test_WAPE"], name="test", orientation="h", marker_color=CAT[0])
    c1.plotly_chart(plot_layout(f, "WAPE: validation vs test", 460), use_container_width=True)
    nb = cload("test_nsc_by_cost.csv")
    pick = c2.selectbox("Model", met["model"].tolist(), index=0)
    sub = nb[nb["model"] == pick]
    order = ["1:2", "1:1", "2:1", "3:1", "4:1"]
    f2 = go.Figure()
    for i, pol in enumerate(sorted(sub["policy"].unique())):
        s = sub[sub["policy"] == pol].set_index("cost_ratio").reindex(order).reset_index()
        f2.add_scatter(x=s["cost_ratio"], y=s["NSC"], mode="lines+markers", name=pol,
                       line=dict(color=[CAT[0], CAT[2], CAT[3]][i % 3]))
    c2.plotly_chart(plot_layout(f2, f"{pick}: NSC by cost ratio c_u:c_o and policy", 400), use_container_width=True)
    with st.expander("Every hyper-parameter configuration tried on validation"):
        st.dataframe(cload("tuning_results.csv"), use_container_width=True, hide_index=True)
    with st.expander("NSC / fill rate / overstock for every model, policy and cost ratio"):
        st.dataframe(nb, use_container_width=True, hide_index=True)
    for f in sorted((FIG / "benchmark").glob("*.png")):
        st.image(str(f), use_container_width=True)


WHATIF_MODELS = ["XGBoost", "Gradient Boosting", "Random Forest", "AdaBoost", "Decision Tree"]


def apply_whatif(X: pd.DataFrame, price_mult, disc, disc_type, holiday, closed_next) -> pd.DataFrame:
    """Edit known-in-advance inputs and recompute every feature derived from them."""
    X = X.copy()
    if price_mult is not None:
        for c in ("price", "price_ratio_lag14", "price_ratio_rmean28"):
            X[c] = X[c] * price_mult
        X["log_price"] = np.log1p(X["price"])
    if disc is not None:
        for i in range(7):
            X[f"type_{i}_discount"] = 0.0
        X[f"type_{disc_type}_discount"] = disc
        X["max_discount"] = disc
        X["n_discount_types"] = float(disc > 0)
        X["discount_vs_usual"] = disc - X["discount_rmean_28"].fillna(0)
    old_eff = X["effective_price"].copy()
    X["effective_price"] = X["price"] * (1 - X["max_discount"])
    X["eff_price_ratio_rmean28"] = X["eff_price_ratio_rmean28"] * (X["effective_price"] / old_eff.replace(0, np.nan))
    if holiday is not None:
        X["holiday"] = float(holiday)
        if holiday:
            X["days_to_next_hol"] = 0.0
            X["days_since_hol"] = 0.0
    if closed_next is not None:
        X["closed_next1"] = float(closed_next)
        if closed_next:
            X["days_to_next_closed"] = 1.0
    return X


def page_whatif():
    st.title("🧪 What-if simulator (live model predictions)")
    st.caption("Pick a product-warehouse and a day in the test window or in the 14 days after the data ends. "
               "Change the planned (known-in-advance) inputs; the trained model re-predicts instantly. "
               "Outcome-like inputs (recent sales, orders, availability up to t−14) stay as they were.")
    if not ready():
        return
    from src.dataset import all_features
    feats = all_features()
    fp = future_preds()
    if input_mode("wi"):
        whatif_batch(feats, set(int(s) for s in fp["sid"].unique()))
        return
    row = series_picker("wi", only=fp["sid"].unique())
    F = app_features(int(row["sid"]))
    c1, c2 = st.columns([1, 1])
    model_name = c1.selectbox("Model", WHATIF_MODELS, index=0)
    dates = F[C.DATE].dt.date.tolist()
    default = len(dates) - 7 if len(dates) > 7 else 0
    day = c2.select_slider("Day t", options=dates, value=dates[default])
    base = F[F[C.DATE].dt.date == day]
    model = load_model(slug(model_name))
    Xb = base[feats]
    is_future = bool(base["is_future"].iloc[0])
    st.markdown(f"**{row['label']}**, day **{day}** ({'future: decided at end of 2024-06-02' if is_future else 'test window'}). "
                f"Planned price **{base['price'].iloc[0]:.2f}**, discount **{base['max_discount'].iloc[0]:.0%}**, "
                f"holiday **{int(base['holiday'].iloc[0])}**, closure next day **{int(base['closed_next1'].iloc[0])}**; "
                f"sales 14 days earlier **{base['lag_14'].iloc[0]:.1f}**, 28-day mean up to t−14 **{base['rmean_28'].iloc[0]:.1f}**.")
    c = st.columns(4)
    pm = c[0].slider("Price change, %", -50, 50, 0, 5)
    dsc = c[1].slider("Discount on the day, %", 0, 70, int(round(float(base["max_discount"].iloc[0]) * 100)), 5)
    dtyp = c[1].selectbox("Discount type", list(range(7)), index=0, help="Which of the 7 Rohlik discount types")
    hol = c[2].toggle("Public holiday on day t", value=bool(base["holiday"].iloc[0]))
    cln = c[3].toggle("Shops closed on day t+1", value=bool(base["closed_next1"].iloc[0]))
    cu, co = cost_controls("wi")
    scale = base["scale"].to_numpy(np.float64)
    y0 = float(model.predict(Xb.to_numpy(np.float32), scale)[0])
    Xw = apply_whatif(Xb, 1 + pm / 100, dsc / 100, dtyp, hol, cln)
    y1 = float(model.predict(Xw.to_numpy(np.float32), scale)[0])
    m, _ = multipliers(model_name, cu, co)
    k = st.columns(4)
    k[0].metric("Forecast ŷ (original plan)", f"{y0:.1f}")
    k[1].metric("Forecast ŷ (what-if)", f"{y1:.1f}", f"{(y1 / y0 - 1) * 100 if y0 > 0 else 0:+.1f}%")
    k[2].metric(f"Stock q = {m:.2f} × ŷ (what-if)", f"{m * y1:.1f}")
    if not is_future:
        k[3].metric("Actual units sold", f"{float(base['y'].iloc[0]):.1f}")
    grid = np.linspace(0.6, 1.4, 17)
    Xg = pd.concat([apply_whatif(Xb, g, dsc / 100, dtyp, hol, cln) for g in grid])
    yg = model.predict(Xg.to_numpy(np.float32), np.repeat(scale, len(grid)))
    dg = np.linspace(0, 0.6, 13)
    Xd = pd.concat([apply_whatif(Xb, 1 + pm / 100, g, dtyp, hol, cln) for g in dg])
    yd = model.predict(Xd.to_numpy(np.float32), np.repeat(scale, len(dg)))
    c1, c2 = st.columns(2)
    f = go.Figure()
    f.add_scatter(x=(grid - 1) * 100, y=yg, mode="lines+markers", line=dict(color=CAT[0]), name="ŷ")
    c1.plotly_chart(plot_layout(f, "Price response: predicted demand vs price change (%)", 330, "units"),
                    use_container_width=True)
    f2 = go.Figure()
    f2.add_scatter(x=dg * 100, y=yd, mode="lines+markers", line=dict(color=CAT[2]), name="ŷ")
    c2.plotly_chart(plot_layout(f2, f"Promotion response: predicted demand vs discount type {dtyp} (%)", 330,
                                "units"), use_container_width=True)
    st.caption("Tree models are piecewise constant, so response curves are step-shaped; flat curves mean the model "
               "relies mostly on recent sales for this product.")


WHATIF_COLUMNS = ["price_change_pct", "discount_pct", "discount_type", "holiday", "closed_next_day"]


def whatif_batch(feats: list[str], allowed: set[int]):
    """What-if simulator, batch: one scenario per row (series id, day, optional changes to the planned inputs);
    the trained model re-predicts every scenario.  Empty optional cells keep the original plan."""
    c1, c2 = st.columns([1, 2])
    model_name = c1.selectbox("Model", WHATIF_MODELS, index=0, key="wib_model")
    c2.markdown("Optional columns (leave a cell empty to keep the original plan): `price_change_pct` −50…50, "
                "`discount_pct` 0…70, `discount_type` 0…6 (default 0), `holiday` and `closed_next_day` 1/0 "
                "(or true/false). `date` is a day of the test window (2024-01-15 … 2024-06-02) or of the 14 days "
                "after the data ends (2024-06-03 … 2024-06-16), written YYYY-MM-DD.")
    cu, co = cost_controls("wib")
    ex = example_ids(2, only=allowed)
    tpl = pd.DataFrame({"id": [ex[0], ex[0], ex[1], ex[1]], "date": ["2024-05-10", "2024-05-10", "2024-06-05", "2024-06-05"],
                        "price_change_pct": ["", "-10", "", "5"], "discount_pct": ["", "20", "", ""],
                        "discount_type": ["", "1", "", ""], "holiday": ["", "", "", "1"], "closed_next_day": ["", "", "", ""]})
    up = read_upload("wib", ["id", "date"], WHATIF_COLUMNS, tpl, "scenario")
    if up is None:
        return
    for c in WHATIF_COLUMNS:
        if c not in up.columns:
            up[c] = ""
    ser = series_table().assign(id=lambda d: d["id"].astype(str)).set_index("id")
    problems, base_rows, edit_rows, info = [], [], [], []
    for i, r in up.iterrows():
        line = i + 2
        key = r["id"][:-2] if r["id"].endswith(".0") else r["id"]
        if key not in ser.index:
            problems.append(f"row {line}: id {r['id']!r} is not one of the {len(ser)} series of the project subset")
            continue
        s = ser.loc[key]
        if int(s["sid"]) not in allowed:
            problems.append(f"row {line}: id {key} ({s['label']}) has no rows in the test window or the next 14 days "
                            f"[status: {s['status']}]")
            continue
        day = pd.to_datetime(r["date"], errors="coerce", format="%Y-%m-%d")
        if pd.isna(day):
            problems.append(f"row {line}: date {r['date']!r} is not a date written YYYY-MM-DD")
            continue
        F = app_features(int(s["sid"]))
        base = F[F[C.DATE] == day]
        if base.empty:
            problems.append(f"row {line}: id {key} has no row on {day.date()} (the product is not listed that day, or "
                            "the day is outside 2024-01-15 … 2024-06-16)")
            continue
        try:
            pm = parse_number(r["price_change_pct"], -50, 50)
            dsc = parse_number(r["discount_pct"], 0, 70)
            dtyp = parse_number(r["discount_type"], 0, 6, integer=True)
            hol = parse_flag(r["holiday"])
            cln = parse_flag(r["closed_next_day"])
        except ValueError as e:
            problems.append(f"row {line}: {e}")
            continue
        Xb = base[feats]
        Xw = apply_whatif(Xb, None if pm is None else 1 + pm / 100, None if dsc is None else dsc / 100,
                          0 if dtyp is None else dtyp, hol, cln)
        base_rows.append(Xb)
        edit_rows.append(Xw)
        b = base.iloc[0]
        info.append({"row": line, "id": key, "series": s["label"], "date": day.date(),
                     "window": "next 14 days" if bool(b["is_future"]) else "test window",
                     "planned price": float(b["price"]), "planned discount": float(b["max_discount"]),
                     "price change %": pm, "discount %": dsc, "discount type": dtyp, "holiday": hol,
                     "closed next day": cln, "scale": float(b["scale"]),
                     "actual units": None if bool(b["is_future"]) else float(b["y"])})
    show_problems(problems, len(info), "scenarios")
    if not info:
        return
    model = load_model(slug(model_name))
    res = pd.DataFrame(info)
    scale = res["scale"].to_numpy(np.float64)
    y0 = model.predict(pd.concat(base_rows)[feats].to_numpy(np.float32), scale)
    y1 = model.predict(pd.concat(edit_rows)[feats].to_numpy(np.float32), scale)
    m, _ = multipliers(model_name, cu, co)
    qcol = f"q = {m:.3f} × y_hat what-if"
    res = res.drop(columns="scale").assign(**{
        "y_hat original plan": np.round(y0, 2), "y_hat what-if": np.round(y1, 2),
        "change %": np.round(np.where(y0 > 0, (y1 / np.where(y0 > 0, y0, 1) - 1) * 100, 0.0), 1),
        qcol: np.round(m * y1, 2)})
    # readable: an empty cell means "kept the original plan"
    res["actual units"] = pd.to_numeric(res["actual units"], errors="coerce")
    res["price change %"] = res["price change %"].map(lambda v: "" if v is None or pd.isna(v) else f"{v:+g}")
    res["discount %"] = res["discount %"].map(lambda v: "" if v is None or pd.isna(v) else f"{v:g}")
    res["discount type"] = res["discount type"].map(lambda v: "" if v is None or pd.isna(v) else str(int(v)))
    for c in ("holiday", "closed next day"):
        res[c] = res[c].map(lambda v: "" if v is None or (not isinstance(v, bool) and pd.isna(v)) else ("yes" if v else "no"))
    res = res[["row", "id", "series", "date", "window", "y_hat original plan", "y_hat what-if", "change %", qcol,
               "actual units", "planned price", "planned discount", "price change %", "discount %", "discount type",
               "holiday", "closed next day"]]
    st.caption(f"Model: {model_name}. Stock q uses the safety margin m = {m:.3f} chosen on validation for "
               f"c_u = {cu:g}, c_o = {co:g}. Outcome-like inputs (sales, orders, availability up to t−14) are unchanged.")
    st.dataframe(res.style.format({"planned price": "{:.2f}", "planned discount": "{:.0%}", "y_hat original plan": "{:.2f}",
                                   "y_hat what-if": "{:.2f}", "change %": "{:+.1f}", qcol: "{:.2f}",
                                   "actual units": "{:.2f}"}, na_rep=""),
                 use_container_width=True, hide_index=True)
    st.download_button(f"Download the predictions ({len(res):,} scenarios, CSV)", res.to_csv(index=False).encode(),
                       file_name=f"whatif_{slug(model_name)}.csv", mime="text/csv")


def page_plan():
    st.title("🗓️ Next-14-days stocking plan")
    st.caption("The data ends on 2024-06-02. Under the 14-day rule, decisions for 2024-06-03 … 2024-06-16 can be made "
               "at the end of 2024-06-02 with the data we already have. Planned prices are carried forward from "
               "the last listed day, no promotions are assumed, and the calendar has no holidays in that "
               "period for CZ, DE or HU.")
    if not ready():
        return
    fp = future_preds()
    models = [m for m in models_available() if m in fp.columns]
    batch = input_mode("plan")
    c1, c2, c3 = st.columns(3)
    if batch:
        model = c1.selectbox("Model", models, index=0)
    else:
        wh = c1.selectbox("Warehouse", sorted(fp["warehouse"].unique()))
        l1 = c2.selectbox("L1 category", ["All"] + sorted(fp["L1"].unique()))
        model = c3.selectbox("Model", models, index=0)
    cu, co = cost_controls("plan")
    policy = st.radio("Stocking policy", POLICIES, index=1, horizontal=True, key="polplan")
    if batch:
        allowed = set(int(s) for s in fp["sid"].unique())
        up = read_upload("plan", ["id"], [], pd.DataFrame({"id": example_ids(3, only=allowed)}), "series")
        if up is None:
            return
        found, problems = resolve_ids(up["id"], allowed, "is not listed on the last day of the data, so it has no "
                                                         "14-day plan")
        show_problems(problems, len(found), "series")
        if found.empty:
            return
        d = fp[fp["sid"].isin(found["sid"].astype(int))]
        wh = f"{len(found)} uploaded series"
    else:
        d = fp[fp["warehouse"] == wh]
        if l1 != "All":
            d = d[d["L1"] == l1]
    q, desc = stock_q(d, model, policy, cu, co)
    out = d[[C.DATE, C.SERIES_ID, "name", "warehouse", "L1", "L2"]].assign(
        forecast_units=d[model].round(2).to_numpy(), stock_units=np.round(q, 2))
    tot = out.groupby(C.DATE)[["forecast_units", "stock_units"]].sum().reset_index()
    f = go.Figure()
    f.add_bar(x=tot[C.DATE], y=tot["stock_units"], name="stock q", marker_color=STOCK)
    f.add_scatter(x=tot[C.DATE], y=tot["forecast_units"], name="forecast ŷ", mode="lines+markers",
                  line=dict(color=CAT[0]))
    st.plotly_chart(plot_layout(f, f"{wh}: total units per day ({desc})", 340, "units"), use_container_width=True)
    st.dataframe(out.sort_values([C.DATE, "stock_units"], ascending=[True, False]), use_container_width=True,
                 hide_index=True, height=420)
    st.download_button("Download stocking plan (CSV)", out.to_csv(index=False).encode(),
                       file_name=f"stocking_plan_{wh}_{model}.csv".replace(" ", "_"), mime="text/csv")


def page_analyses():
    st.title("🔬 Additional analyses (A, C, E)")
    tA, tC, tE = st.tabs(["A · Feature analysis & ablation", "C · Model efficiency", "E · Error analysis"])
    with tA:
        ab = cload("ablation.csv")
        if ab is None:
            st.info("Run `python -m analyses.ablation`.")
        else:
            full = ab[ab["config"] == "full"].set_index("model")["val_WAPE"]
            logo = ab[ab["type"] == "leave-one-group-out"].copy()
            logo["delta"] = logo["val_WAPE"] - logo["model"].map(full)
            piv = logo.pivot_table(index="config", columns="model", values="delta")
            f = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index, colorscale="RdBu_r", zmid=0,
                                     text=np.round(piv.values, 4), texttemplate="%{text}",
                                     hovertemplate="%{y} / %{x}: ΔWAPE %{z:.4f}<extra></extra>"))
            st.plotly_chart(plot_layout(f, "Leave-one-group-out: change in validation WAPE (red = group helps)", 430),
                            use_container_width=True)
            st.dataframe(ab.pivot_table(index=["type", "config"], columns="model", values="val_WAPE").round(4),
                         use_container_width=True)
        for f in sorted((FIG / "ablation").glob("*.png")):
            st.image(str(f), use_container_width=True)
    with tC:
        ef = cload("efficiency_final.csv")
        if ef is not None:
            st.dataframe(ef, use_container_width=True, hide_index=True)
        for f in sorted((FIG / "efficiency").glob("*.png")):
            st.image(str(f), use_container_width=True)
    with tE:
        es = jload("errors_summary.json")
        if es:
            st.json(es)
        seg = cload("errors_by_segment.csv")
        if seg is not None:
            s = st.selectbox("Segment", seg["segment"].unique())
            mods = st.multiselect("Models", seg["model"].unique().tolist(),
                                  default=[models_available()[0], "Seasonal mean (same weekday)"])
            d = seg[(seg["segment"] == s) & (seg["model"].isin(mods))]
            f = go.Figure()
            for m in mods:
                dm = d[d["model"] == m]
                f.add_bar(x=dm["value"], y=dm["WAPE"], name=m, marker_color=color_of(m))
            st.plotly_chart(plot_layout(f, f"Test WAPE by {s}", 380), use_container_width=True)
        rules = R / "errors_tree_rules.txt"
        if rules.exists():
            st.code(rules.read_text())
        for f in sorted((FIG / "errors").glob("*.png")):
            st.image(str(f), use_container_width=True)


def page_methods():
    st.title("ℹ️ Methods, rules and assumptions")
    st.markdown(f"""
**The 14-day rule.** A prediction for day *t* may only use information available at the end of day *t − 14*.
Outcome-like columns (sales, total_orders, availability) enter the model only after `shift(14)`; every rolling
statistic is computed on the shifted series. Known-in-advance columns (planned price, planned discounts,
holiday / closure / school calendars, calendar fields) are used for day *t*. Static columns are integer codes
fitted on development data.

**Proof (tests/test_leakage.py).** Every outcome-like value after a cutoff date is replaced by random noise and
the features are rebuilt: **0 of 118** features change on any day up to cutoff + 14 (two cutoffs, 510,760 rows),
while a deliberately leaky 13-day build is detected (54–56 features change).

**Protocol.** n_test = round(0.10 × D); validation = the last n_test days before the test window (time split only);
all tuning, feature and policy choices use validation; models are refitted once on all development data; the test
window is evaluated once (`results/test_run_log.json`).

**Metrics.** WAPE = Σ|y − ŷ| / Σy (primary). NSC = Σ[c_u·(y − q)⁺ + c_o·(q − y)⁺] / Σy. The PDF names NSC but does not
define it; we use this stocking cost normalised like WAPE (with c_u = c_o = 1 and q = ŷ, NSC = WAPE). The safety margin
m in q = m·ŷ is chosen on the validation window by minimising NSC (its derivative changes sign at the optimum).

**Models (course topics only).** Least squares, Ridge (L2) and LASSO (L1) regression, PCA + least squares,
Decision Tree regression, Random Forest (bagging, out-of-bag estimate), AdaBoost, Gradient Boosting, XGBoost;
K-means (elbow method) in the error analysis.
Primary assumption: c_u = {C.C_UNDER:g}, c_o = {C.C_OVER:g}; every result is also reported for 1:1, 2:1, 3:1, 4:1 and 1:2.

**Limitations.** Observed sales are *censored* demand when a product runs out (availability < 1); the cost ratio
is assumed; one test window; planned prices for future days are carried forward.
""")
    lt = jload("leakage_test.json")
    if lt:
        st.subheader("Leakage test output")
        st.json(lt)
    st.subheader("Column audit")
    st.dataframe(cload("column_audit.csv"), use_container_width=True, hide_index=True)


pg = st.navigation([
    st.Page(page_overview, title="Overview", icon="📦", default=True),
    st.Page(page_data, title="Data explorer", icon="🔍", url_path="data"),
    st.Page(page_forecast, title="Forecast & stock", icon="📈", url_path="forecast"),
    st.Page(page_leaderboard, title="Model benchmark", icon="🏆", url_path="benchmark"),
    st.Page(page_whatif, title="What-if simulator", icon="🧪", url_path="whatif"),
    st.Page(page_plan, title="Next-14-days plan", icon="🗓️", url_path="plan"),
    st.Page(page_analyses, title="Analyses A · C · E", icon="🔬", url_path="analyses"),
    st.Page(page_methods, title="Methods & rules", icon="ℹ️", url_path="methods"),
])
pg.run()
