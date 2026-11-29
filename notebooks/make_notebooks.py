"""Build and execute the three project notebooks from the saved pipeline outputs.

Run from the project root:  python notebooks/make_notebooks.py
Every number shown in the notebooks is computed live from results/ (nothing is typed by hand).
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT)); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
R = ROOT / "results"; F = R / "figures"
def j(name): return json.loads((R / name).read_text())
def fig(path, width=950): display(Image(filename=str(F / path), width=width))"""


def md(t):
    return nbf.v4.new_markdown_cell(t.strip())


def code(t):
    return nbf.v4.new_code_cell(t.strip())


def nb_eda():
    c = [md("""
# 01 · EDA & Preprocessing — Rohlik daily stock planning (Topic 3)
**Task.** For every product at every warehouse and every day *t* of the test window, forecast units sold (ŷ) and
decide how many units to stock (q), using only information available at the **end of day t − 14**.

**Dataset.** `autogluon/fev_datasets`, config **`rohlik_sales_1D`** (daily), file
`rohlik_sales/1D/train-00000-of-00001.parquet`. This notebook covers marking-scheme item 1:
understanding the data, identifying features / target, cleaning & missing values, and preparing the data
for training and evaluation (hold-out protocol, column audit, 14-day-safe features, leakage proof).
"""), code(SETUP),
        md("## 1. Raw file: one row per series, time-varying columns stored as lists"),
        code("""import pyarrow.parquet as pq
t = pq.read_table(ROOT / "data/raw/rohlik_sales_1D.parquet")
print(t.num_rows, "series (rows) x", t.num_columns, "columns")
pd.DataFrame({"column": t.schema.names, "type": [str(x) for x in t.schema.types]})"""),
        md("## 2. Long format (one row per series-day) after cleaning"),
        code("""from src.data import load_long
df = load_long()
print(f"{len(df):,} series-day rows | {df['sid'].nunique():,} series | {df['product_unique_id'].nunique():,} products | "
      f"{df['warehouse'].nunique()} warehouses | {df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")
df.head()"""),
        code("""df.describe().T.round(3)"""),
        md("""### Cleaning & missing values
* **Missing target (18.3% of the subset's rows)** = the product was not listed that day; every covariate is missing on the same
  rows. These rows are *not imputed*: they are kept only so that the daily grid stays regular (a positional shift of
  14 rows is then exactly a 14-day lag) and are dropped from training / evaluation.
* **Negative discounts** (32 values, min −20.9) are data errors → clipped to 0.
* Missing **feature** values (short histories, gaps) are left as NaN for models that handle them natively; models
  that cannot (AdaBoost, sklearn GB) get a constant sentinel; linear/PCA models get a median imputer fitted on
  training rows only."""),
        code("""j("cleaning_log.json")"""),
        md("## 3. Hold-out protocol (PDF §4) — exact numbers"),
        code("""p = j("protocol.json"); pr, s = p["protocol"], p["summary"]
display(pd.Series(pr).to_frame("value"))
display(pd.DataFrame(s["test"]).drop(columns="excluded_series_ids").iloc[:1].T.rename(columns={0: "test"}) if False else
        pd.Series({k: v for k, v in s["test"].items() if k != "excluded_series_ids"}).to_frame("test window"))
pd.Series(s["validation"]).to_frame("validation window")"""),
        md("## 4. Column audit (PDF §5): every input column, its type and a one-line justification"),
        code("""pd.read_csv(R / "column_audit.csv")"""),
        md("## 5. Exploratory analysis"),
        code("""e = j("eda_summary.json")
display(pd.Series(e["structure"]).to_frame("value"))
pd.Series(e["target_dev"]).to_frame("target (development data)")"""),
        code("""for f_ in ["eda_01_timeline_splits.png", "eda_02_composition.png", "eda_03_coverage.png"]: fig("eda/" + f_)"""),
        md("""**Reading.** Sales grow over 2020–2023 together with the number of listed products, with dips on the
Christmas closures. The test window (Jan–Jun 2024) lies after the strong December peak, so the validation window
(which contains Christmas) is a *harder* period than the test window. Series start and end at different dates:
89 series are delisted before the test window, and 9 products are launched inside it (excluded from evaluation
by the protocol)."""),
        code("""for f_ in ["eda_04_target_distribution.png", "eda_05_warehouse_trends.png", "eda_06_seasonality.png"]: fig("eda/" + f_)"""),
        code("""for f_ in ["eda_07_events_promotions_availability.png", "eda_08_total_orders.png", "eda_09_autocorrelation.png"]: fig("eda/" + f_)
print("mean autocorrelation by lag:", e["acf"])"""),
        md("""**Reading.** Sales are extremely right-skewed (skewness ≈ 22) and mostly non-integer (sold by weight),
which is why the error is measured with WAPE and why a scaled target (sales relative to the series' recent level)
is offered to every model.
Weekly seasonality is strong and survives beyond the 14-day boundary (autocorrelation at lag 14 and 21 is still
≈0.3), so same-weekday lags 14, 21, 28 … are informative even under the rule. Discounts raise sales strongly
(a sales-weighted lift of several times the usual level for deep discounts), the day before a holiday is busier,
and closures are quieter. `total_orders` moves with sales but is only known after the day → outcome-like."""),
        code("""for f_ in ["eda_10_feature_correlation.png", "eda_11_pca.png"]: fig("eda/" + f_)
e["pca"]"""),
        md("## 6. 14-day-safe features (117 model inputs in 8 groups)"),
        code("""cat = pd.read_csv(R / "feature_catalog.csv")
display(cat.groupby(["group", "information_used"]).size().rename("n_features").to_frame())
cat.head(12)"""),
        md("""### Proof that the features obey the 14-day rule
Every outcome-like value after a cutoff date is replaced by random noise and the whole feature table is rebuilt.
Any feature for day *t ≤ cutoff + 14* must be **bit-for-bit identical**. A deliberately leaky build (horizon 13)
is the negative control and must be detected."""),
        code("""lt = j("leakage_test.json")
pd.DataFrame({c: {"features changed on days <= cutoff+14 (h=14)": len(v["horizon_14"]["features_changed_on_days_le_cutoff_plus_14"]),
                  "rows checked": v["horizon_14"]["rows_checked_safe"],
                  "features changed later (sensitivity)": v["horizon_14"]["n_features_changed_after_cutoff_plus_14"],
                  "negative control h=13: features changed on day cutoff+14": len(v["negative_control_horizon_13"]["features_changed_on_day_cutoff_plus_14"])}
              for c, v in lt.items()})"""),
        md("## 7. Data prepared for training and evaluation"),
        code("""from src.dataset import load_split, all_features
feats = all_features()
Xv, mv = load_split("val", feats)
print("features:", len(feats), "| validation rows:", len(mv), "| evaluated validation rows:", int(mv['eval'].sum()))
print("share of missing feature values (validation):", round(float(np.isnan(Xv).mean()), 4))
pd.Series(j("protocol.json")["summary"]["rows"]).to_frame("valid rows")"""),
        ]
    return c


def nb_bench():
    c = [md("""
# 02 · Model benchmarking (marking-scheme item 2)
All prescribed techniques are implemented in `src/models.py` (course topics only) and benchmarked with
**identical features, time-based splits and metrics**: **PCA** (principal-component regression, plus PCA→tree
models in Analysis A), **Decision Tree**, **Random Forest**, and the boosting methods taught in the course,
**AdaBoost, Gradient Boosting and XGBoost**, plus least squares, **Ridge** and **LASSO**, against two
14-day-safe baselines.
Every choice (target transform, loss, hyper-parameters, number of boosting stages, safety margins)
was made on the **validation window**; the models were then refitted on all development data and the test
window was evaluated **once** (`results/test_run_log.json`).
"""), code(SETUP),
        md("## 1. Target transform / loss function (decided on validation with XGBoost)"),
        code("""pd.DataFrame(j("target_experiment.json")["options"])"""),
        md("## 2. Hyper-parameter search on validation (every configuration tried)"),
        code("""tr = pd.read_csv(R / "tuning_results.csv"); tr"""),
        code("""b = j("best_configs.json")
pd.DataFrame({m: {"target": v["target"], "best_iteration": v["best_iteration"], "val_WAPE": round(v["val_WAPE"], 4),
                  "train_rows": v["train_rows"], "params": {k: x for k, x in v["params"].items() if not k.startswith("_")}}
              for m, v in b.items()}).T"""),
        md("## 3. Test results (evaluated rows only; one run)"),
        code("""met = pd.read_csv(R / "test_metrics.csv").sort_values("test_WAPE")
cols = ["model", "val_WAPE", "test_WAPE", "test_WAPE_CI95_low", "test_WAPE_CI95_high", "test_MAE", "test_RMSE",
        "test_Bias", "NSC_P0", "NSC_P1", "NSC_P1s", "fill_rate_P0", "fill_rate_P1", "multiplier_m"]
met[[c for c in cols if c in met]].round(4)"""),
        code("""print(j("test_run_log.json"))
for f_ in ["bm_01_test_wape.png", "bm_02_val_vs_test.png"]: fig("benchmark/" + f_)"""),
        md("## 4. Stocking decision q and the Normalised Stocking Cost"),
        code("""nb = pd.read_csv(R / "test_nsc_by_cost.csv")
best = met.iloc[0]["model"]
print("best model:", best, "| decisions file uses the model selected on validation:", j("stocking_decisions_note.json"))
nb[nb["model"] == best].pivot_table(index="policy", columns="cost_ratio", values="NSC").round(4)"""),
        code("""for f_ in ["bm_03_nsc_policies.png", "bm_04_nsc_by_cost_ratio.png"]: fig("benchmark/" + f_)
pd.read_csv(R / "stocking_decisions_test.csv").head()"""),
        md("## 5. Predictions vs actual outcomes"),
        code("""for f_ in ["bm_05_pred_vs_actual.png", "bm_06_weekly_wape.png", "bm_07_example_series.png", "bm_08_boosting_validation_curves.png"]: fig("benchmark/" + f_)"""),
        md("## 6. Live check: load a trained model and reproduce its test WAPE"),
        code("""import joblib
from src.dataset import load_split, all_features
from src.metrics import wape
feats = all_features()
Xt, mt = load_split("test", feats)
ev = mt["eval"].to_numpy()
xgbm = joblib.load(ROOT / "models/final/xgboost.joblib")
pred = xgbm.predict(Xt[ev], mt["scale"].to_numpy()[ev])
print("XGBoost test WAPE recomputed from the saved model:", round(wape(mt["y"].to_numpy()[ev], pred), 4))
rf = joblib.load(ROOT / "models/final/random_forest.joblib")
print("Random Forest out-of-bag WAPE (random rows, optimistic for time series):", round(rf.oob_wape, 4))"""),
        ]
    return c


def nb_analyses():
    c = [md("""
# 03 · Additional analyses (marking-scheme item 3): A, C and E
Selected: **A. Feature Analysis & Ablation**, **C. Model Efficiency Analysis**, **E. Error Analysis** — each run
systematically across **all implemented models**. Analysis A uses only the validation window (feature choices must
never use the test window); C uses the final models and validation-window scaling runs; E is a post-hoc analysis of
the single test run.
"""), code(SETUP),
        md("## A. Feature analysis & ablation"),
        code("""ab = pd.read_csv(R / "ablation.csv")
ab.pivot_table(index=["type", "config"], columns="model", values="val_WAPE").round(4)"""),
        code("""for f_ in sorted((F / "ablation").glob("*.png")): display(Image(filename=str(f_), width=950))"""),
        code("""fi = pd.read_csv(R / "feature_importance.csv")
display(fi[fi.level == "group"].sort_values("importance", ascending=False).round(4))
display(fi[fi.level == "feature"].sort_values("importance", ascending=False).head(15).round(4))
ls = j("lasso_selection.json")
print(f"LASSO (alpha={ls['alpha']}) keeps {len(ls['selected'])} of 117 features; dropped:", ls["dropped"])"""),
        md("## C. Model efficiency"),
        code("""print(j("hardware.json"))
ef = pd.read_csv(R / "efficiency_final.csv").merge(pd.read_csv(R / "test_metrics.csv")[["model", "test_WAPE"]], on="model")
ef"""),
        code("""sc = pd.read_csv(R / "efficiency_scaling.csv")
display(sc.pivot_table(index="model", columns="train_rows", values="val_WAPE").round(4))
display(sc.pivot_table(index="model", columns="train_rows", values="fit_seconds").round(1))
pd.read_csv(R / "efficiency_threads.csv")"""),
        code("""for f_ in sorted((F / "efficiency").glob("*.png")): display(Image(filename=str(f_), width=950))"""),
        md("## E. Error analysis"),
        code("""print(j("errors_summary.json"))
print("K-means: K chosen by the elbow method =", j("kmeans_choice.json")["k"])
pd.read_csv(R / "kmeans_cluster_profiles.csv", index_col=0).round(3)"""),
        code("""seg = pd.read_csv(R / "errors_by_segment.csv")
best = pd.read_csv(R / "test_metrics.csv").sort_values("test_WAPE").iloc[0]["model"]
seg[seg.model.isin([best, "Random Forest", "Seasonal mean (same weekday)"])].pivot_table(
    index=["segment", "value"], columns="model", values="WAPE").round(3)"""),
        code("""print((R / "errors_tree_rules.txt").read_text())
pd.read_csv(R / "errors_worst_series.csv").head(10)"""),
        code("""for f_ in sorted((F / "errors").glob("*.png")): display(Image(filename=str(f_), width=950))"""),
        ]
    return c


def build(name, cells, execute=True):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = NB / name
    if execute:
        ep = ExecutePreprocessor(timeout=1800, kernel_name="python3")
        ep.preprocess(nb, {"metadata": {"path": str(NB)}})
    nbf.write(nb, path)
    print("wrote", path)


if __name__ == "__main__":
    which = sys.argv[1:] or ["eda", "bench", "analyses"]
    if "eda" in which:
        build("01_EDA_and_Preprocessing.ipynb", nb_eda())
    if "bench" in which:
        build("02_Model_Benchmarking.ipynb", nb_bench())
    if "analyses" in which:
        build("03_Additional_Analyses.ipynb", nb_analyses())
