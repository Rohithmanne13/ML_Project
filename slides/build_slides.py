"""Build the presentation deck from the saved results (python-pptx, 16:9).

Run from the project root:  python slides/build_slides.py   -> slides/Stock_Planning_Presentation.pptx
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
F = R / "figures"
UI = ROOT / "report" / "figures"
BLUE = RGBColor(0x25, 0x7D, 0xE0)
ORANGE = RGBColor(0xF4, 0x72, 0x30)
INK = RGBColor(0x19, 0x19, 0x19)
GREY = RGBColor(0x66, 0x66, 0x66)
W, H = Inches(13.333), Inches(7.5)


TEAM = ['Manne Rohith Sai - BT2024144', 'Sunnapu Suhith Reddy - BT2024066', 'Repalle Dhanush - BT2024155', 'Lingutla Neelesh - BT2024152', 'Muliki Bala Samba Siva Brijesh - BT2024263']


def j(n):
    return json.loads((R / n).read_text())


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = W, H
        self.blank = self.p.slide_layouts[6]
        self.n = 0

    def slide(self, title, subtitle=None):
        s = self.p.slides.add_slide(self.blank)
        self.n += 1
        bar = s.shapes.add_shape(1, 0, 0, W, Inches(0.12))
        bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
        tb = s.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.8))
        p = tb.text_frame.paragraphs[0]
        p.text = title; p.font.size = Pt(28); p.font.bold = True; p.font.color.rgb = INK
        if subtitle:
            p2 = tb.text_frame.add_paragraph()
            p2.text = subtitle; p2.font.size = Pt(14); p2.font.color.rgb = GREY
        ft = s.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(1.3), Inches(0.3))
        q = ft.text_frame.paragraphs[0]; q.text = str(self.n); q.font.size = Pt(10); q.font.color.rgb = GREY
        return s

    def bullets(self, s, items, x=0.5, y=1.35, w=12.3, h=5.6, size=18):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame; tf.word_wrap = True
        for i, it in enumerate(items):
            lvl = 1 if it.startswith("  ") else 0
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = ("• " if lvl == 0 else "– ") + it.strip()
            p.level = lvl
            p.font.size = Pt(size - 3 * lvl); p.font.color.rgb = INK if lvl == 0 else GREY
            p.space_after = Pt(6)
        return tb

    def image(self, s, path, x, y, w=None, h=None):
        if not Path(path).exists():
            return
        kw = {}
        if w: kw["width"] = Inches(w)
        if h: kw["height"] = Inches(h)
        s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)

    def table(self, s, df, x, y, w, h, size=12, col_w=None):
        rows, cols = df.shape[0] + 1, df.shape[1]
        t = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h)).table
        for j_, c in enumerate(df.columns):
            cell = t.cell(0, j_); cell.text = str(c)
            cell.text_frame.paragraphs[0].font.size = Pt(size); cell.text_frame.paragraphs[0].font.bold = True
        for i in range(df.shape[0]):
            for j_ in range(cols):
                v = df.iat[i, j_]
                cell = t.cell(i + 1, j_)
                cell.text = f"{v:.4f}" if isinstance(v, float) else str(v)
                cell.text_frame.paragraphs[0].font.size = Pt(size)
        if col_w:
            for j_, cw in enumerate(col_w):
                t.columns[j_].width = Inches(cw)
        return t

    def save(self, path):
        self.p.save(path)


def main():
    p = j("protocol.json"); pr, ts = p["protocol"], p["summary"]["test"]
    e = j("eda_summary.json")
    met = pd.read_csv(R / "test_metrics.csv").sort_values("test_WAPE")
    best = met.iloc[0]
    base = met[met["model"] == "Seasonal mean (same weekday)"].iloc[0]
    te = j("target_experiment.json")
    lt = j("leakage_test.json")
    d = Deck()

    s = d.slide("How Many Should We Stock?", "Daily retail stock planning with machine learning  ·  "
                "ML course project, Topic 3")
    d.bullets(s, ["Dataset: autogluon/fev_datasets · rohlik_sales_1D (daily)",
                  f"{e['structure']['series']:,} product-warehouse series · {e['structure']['products']:,} products · "
                  f"{e['structure']['warehouses']} warehouses · {pr['first_date']} → {pr['last_date']}",
                  f"Best model: {best['model']} · test WAPE {best['test_WAPE']:.3f} "
                  f"({(1 - best['test_WAPE'] / base['test_WAPE']) * 100:.0f}% better than the seasonal baseline)"],
              y=1.6, h=2.4, size=20)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(4.3), Inches(12.3), Inches(2.6))
    tf = tb.text_frame
    for i, name in enumerate(TEAM):
        q = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        q.text = name; q.font.size = Pt(18); q.font.color.rgb = INK; q.space_after = Pt(4)

    s = d.slide("The task", "For every series (product @ warehouse) and every day t of the test window")
    d.bullets(s, ["ŷ: forecast of units sold on day t → scored with WAPE = Σ|y − ŷ| / Σy (primary metric)",
                  "q: units to stock for day t → scored with the Normalised Stocking Cost (decision metric)",
                  "  NSC = Σ[c_u·(y − q)⁺ + c_o·(q − y)⁺] / Σy   (stocking cost; PDF names NSC but does not define it)",
                  "  main setting c_u = 2, c_o = 1 (a lost sale costs twice a wasted unit); also 1:1, 3:1, 4:1, 1:2",
                  "The 14-day rule: the decision for day t is made at the END of day t − 14",
                  "  allowed: outcomes lagged ≥ 14 days · known-in-advance (calendar, planned price & promotions) · static",
                  "  not allowed: sales on t−13 … t, statistics using data after t − 14",
                  "q = ŷ is always reported so that models are compared fairly"])

    s = d.slide("Data and hold-out protocol", "Exactly as in PDF §4: time-based splits, test window used once")
    tab = pd.DataFrame({"item": ["D (days)", "n_test = round(0.1·D)", "Test window", "Validation window",
                                 "Training window", "Evaluated series", "Excluded series (no valid dev obs)",
                                 "Series without test rows", "Evaluated test rows"],
                        "value": [pr["D"], pr["n_test"], f"{pr['test_start']} → {pr['test_end']}",
                                  f"{pr['val_start']} → {pr['val_end']}", f"{pr['train_start']} → {pr['train_end']}",
                                  f"{ts['n_series_evaluated']:,}", ts["n_series_excluded_no_valid_dev_obs"],
                                  f"{ts['n_series_without_any_valid_test_row']:,}", f"{ts['n_evaluated_test_rows']:,}"]})
    d.table(s, tab, 0.5, 1.4, 5.6, 4.2, 13, [2.9, 2.7])
    d.image(s, F / "eda" / "eda_01_timeline_splits.png", 6.4, 1.4, w=6.6)

    s = d.slide("Column audit (PDF §5)", "Each input column, its type and why; ambiguous → outcome-like")
    au = pd.read_csv(R / "column_audit.csv")
    au["justification"] = au["justification"].str.slice(0, 95)
    d.table(s, au[["column", "type", "justification"]], 0.4, 1.3, 12.5, 5.6, 10, [2.6, 2.6, 7.3])

    s = d.slide("What the data says (EDA)")
    d.image(s, F / "eda" / "eda_07_events_promotions_availability.png", 0.3, 1.3, w=12.7)
    d.bullets(s, [f"Sales are right-skewed (skewness {e['target_dev']['skewness']:.0f}) and "
                  f"{e['target_dev']['share_non_integer']:.0%} non-integer (sold by weight) → WAPE, scaled target",
                  "Discounts lift sales strongly; the day before a holiday is busier; closures are quieter",
                  "Stock-outs (availability < 1) censor demand → a limitation of any sales-based model"],
              y=5.0, h=2.2, size=15)

    s = d.slide("Seasonality and why lag-14 information still works")
    d.image(s, F / "eda" / "eda_06_seasonality.png", 0.3, 1.25, w=7.2)
    d.image(s, F / "eda" / "eda_09_autocorrelation.png", 7.6, 1.4, w=5.5)
    d.bullets(s, [f"Lag-1 autocorrelation {round(e['acf']['1'] + 1e-9, 2):.2f}, lag-14 {round(e['acf']['14'] + 1e-9, 2):.2f}, lag-21 {round(e['acf']['21'] + 1e-9, 2):.2f}: "
                  "the weekly pattern survives beyond the 14-day boundary",
                  "→ same-weekday lags (14, 21, 28, 35, 42) and weekday profiles are the core features"],
              y=5.2, h=2, size=15)

    s = d.slide("14-day-safe features + a proof of no leakage")
    cat = pd.read_csv(R / "feature_catalog.csv")
    g = cat.groupby("group").size().reindex(["lags", "rolling", "calendar", "events", "price_promo",
                                             "outcome_lagged", "static", "hierarchy"]).reset_index()
    g.columns = ["group", "features"]
    d.table(s, g, 0.5, 1.4, 4.2, 4.0, 13)
    c0 = list(lt)[0]
    d.bullets(s, ["Outcome-like columns pass through shift(14) BEFORE every lag / rolling window / aggregate",
                  "Known-in-advance (price, discounts, calendars) used for day t; static codes fitted on dev data",
                  "Leakage test: replace every outcome after a cutoff with noise, rebuild all features:",
                  f"  0 of {lt[c0]['horizon_14']['n_features']} features change on any day ≤ cutoff + 14 "
                  f"(2 cutoffs, {sum(v['horizon_14']['rows_checked_safe'] for v in lt.values()):,} rows, bit-for-bit)",
                  f"  negative control (horizon 13) IS detected: "
                  f"{len(lt[c0]['negative_control_horizon_13']['features_changed_on_day_cutoff_plus_14'])} features change",
                  "The test caught two real bugs: a global median (future data) and cross-series rounding"],
              x=5.0, y=1.4, w=8, size=16)

    s = d.slide("Target transform and loss: decided on validation")
    tx = pd.DataFrame(te["options"])[["target", "loss", "val_WAPE", "val_bias", "best_iteration", "seconds"]]
    d.table(s, tx, 0.5, 1.4, 7.2, 3.2, 13)
    logb = [o["val_bias"] for o in te["options"] if o["target"] == "log"][0]
    d.bullets(s, [f"XGBoost, early stopping on validation. Chosen: target = {te['chosen']['target']}, "
                  f"{te['chosen']['loss']} loss (val WAPE {te['chosen']['val_WAPE']:.4f})",
                  "Squared loss = maximum likelihood with Gaussian noise; absolute (L1) loss = alternative loss",
                  f"log target under-forecasts after back-transform (bias {logb:+.1%}): bad for stocking",
                  "Scaled target z = y/scale (sample weight = scale) is tried per model: it rescues linear models"],
              x=8.0, y=1.4, w=5, size=15)

    s = d.slide("Models benchmarked (all tuned on validation)")
    b = j("best_configs.json")
    rows = []
    for m in met["model"]:
        loss = {"reg:absoluteerror": "absolute (L1)", "reg:squarederror": "squared",
                "absolute_error": "absolute (L1)", "squared_error": "squared"}
        cfg = {k: loss.get(v, v) for k, v in b[m]["params"].items() if not k.startswith("_")
               and k != "early_stopping_rounds" and not (k == "n_estimators" and b[m]["best_iteration"])}
        txt = ", ".join(f"{k}={v}" for k, v in cfg.items())[:95]
        rows.append({"model": m, "target": b[m]["target"], "iterations": b[m]["best_iteration"] or "-",
                     "key settings": txt})
    d.table(s, pd.DataFrame(rows), 0.4, 1.3, 12.5, 5.6, 10, [3.2, 0.9, 1.1, 7.3])

    s = d.slide("Benchmark: forecast accuracy on the test window")
    d.image(s, F / "benchmark" / "bm_01_test_wape.png", 0.3, 1.25, h=5.9)
    tb = met[["model", "val_WAPE", "test_WAPE", "test_Bias", "NSC_P0", "NSC_P1"]].head(8).copy()
    tb["model"] = tb["model"].str.slice(0, 22)
    d.table(s, tb, 7.0, 1.4, 6.0, 3.6, 10, [2.0, 0.8, 0.8, 0.8, 0.8, 0.8])

    s = d.slide("From forecast to stock: a safety margin chosen on validation")
    d.image(s, F / "benchmark" / "bm_04_nsc_by_cost_ratio.png", 0.3, 1.3, w=12.7)
    lg = best
    d.bullets(s, [f"{lg['model']}, c_u:c_o = 2:1 → NSC with q = ŷ {lg['NSC_P0']:.3f}; q = m·ŷ (m = {lg['multiplier_m']:.2f}) "
                  f"{lg['NSC_P1']:.3f}; one margin per category {lg['NSC_P1s']:.3f}",
                  "m minimises the validation stocking cost NSC(m) (its derivative changes sign at the optimum)"],
              y=5.6, h=1.6, size=15)

    for title, figs in (("Analysis A: feature ablation", ["ab_01_leave_one_group_out.png", "ab_04_lead_time.png"]),
                        ("Analysis A: dimensionality reduction vs feature selection",
                         ["ab_03_pca_vs_selection.png", "ab_05_feature_importance.png"]),
                        ("Analysis C: model efficiency", ["ef_01_accuracy_vs_cost.png", "ef_02_costs.png"]),
                        ("Analysis E: error analysis", ["er_01_wape_by_segment.png", "er_04_error_concentration.png"])):
        s = d.slide(title)
        folder = {"A": "ablation", "C": "efficiency", "E": "errors"}[title.split()[1][0]]
        d.image(s, F / folder / figs[0], 0.3, 1.25, w=7.4)
        d.image(s, F / folder / figs[1], 7.8, 1.25, w=5.3)

    s = d.slide("The user interface (Streamlit, integrated with the trained models)")
    shots = ["ui_overview.png", "ui_forecast_stock.png", "ui_whatif.png", "ui_plan.png"]
    for i, sh in enumerate(shots):          # 2 x 2 grid, fixed height so the pictures never overlap
        d.image(s, UI / sh, 2.0 + (i % 2) * 5.5, 1.2 + (i // 2) * 2.85, h=2.75)
    d.bullets(s, ["Four pages also take batch input: upload a CSV file (template provided); every result can be "
                  "downloaded as CSV"], y=6.85, h=0.4, size=14)

    s = d.slide("Conclusions, limitations, next steps")
    d.bullets(s, [f"Boosting wins: {best['model']} test WAPE {best['test_WAPE']:.3f} vs seasonal baseline "
                  f"{base['test_WAPE']:.3f}; the top two and the baselines rank the same on validation and test",
                  "A safety margin chosen on validation lowers the stocking cost clearly vs q = ŷ",
                  "Only course methods: least squares, Ridge, LASSO, PCA, Decision Tree, Random Forest, AdaBoost, "
                  "Gradient Boosting, XGBoost, K-means",
                  "The 14-day rule is enforced in code and proven by a corruption test",
                  "Limitations: censored demand at stock-outs; NSC cost ratio assumed; one test window; "
                  "future prices carried forward",
                  "Next (course topics): elastic net, Gaussian-mixture clustering of demand profiles, "
                  "per-category cost ratios"])

    out = ROOT / "slides" / "Stock_Planning_Presentation.pptx"
    d.save(out)
    print("wrote", out, d.n, "slides")


if __name__ == "__main__":
    main()
