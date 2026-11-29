"""Phase 2 -- the ONE test run (PDF s.4: "Use the test window once, for final numbers only").

1. Refit every chosen configuration (src/tune.py) on ALL development data
   (train + validation), with the number of boosting iterations fixed from validation.
2. Predict every test-window row and the 14 future days after the data ends.
3. Stocking quantity q for every row:
     P0  q = y_hat                                  (always reported)
     P1  q = m * y_hat, safety margin m chosen on validation (minimises validation NSC)
     P1s q = m_L1 * y_hat, one safety margin per L1 category (chosen on validation)
4. Metrics on the evaluated rows only (valid test rows of series with >= 1 valid
   development observation).  Series-bootstrap 95% confidence intervals for WAPE.
A guard file prevents accidental re-runs (every run is appended to the log).

Step 1 can be done beforehand, per model and in parallel, with
      python -m src.final --fit-only "Decision Tree" "AdaBoost"
which reads ONLY development data (no test-window data at all) and saves the fitted model with a
record of the configuration it was fitted with.  The test run then loads each saved model whose
record matches the chosen configuration, and refits any other model itself.

Run:  python -m src.final
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .dataset import all_features, load_split, split_size, subsample_index
from .metrics import forecast_metrics, stocking_metrics
from .models import BASELINES, LINEAR_MODELS, MODEL_CLASSES
from .policies import apply_segment_multipliers, fit_multiplier, fit_segment_multipliers, q_from_multiplier
from .protocol import load_protocol
from .tune import BEST_FILE, SUBSAMPLE_MODELS, VAL_PRED_FILE

FINAL_DIR = C.MODELS_DIR / "final"
TEST_PRED_FILE = C.RESULTS / "test_predictions.parquet"
FUTURE_PRED_FILE = C.RESULTS / "future_predictions.parquet"
RUN_LOG = C.RESULTS / "test_run_log.json"
MODEL_ORDER = list(MODEL_CLASSES)


def _slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower()


def bootstrap_wape(df: pd.DataFrame, col: str, n_boot: int = 1000, seed: int = C.SEED) -> tuple:
    """95% CI of WAPE by resampling SERIES with replacement (errors within a series are correlated)."""
    g = df.assign(ae=(df[col] - df["y"]).abs()).groupby("sid")[["ae", "y"]].sum()
    ae, y = g["ae"].to_numpy(), g["y"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    w = ae[idx].sum(1) / y[idx].sum(1)
    return float(np.percentile(w, 2.5)), float(np.percentile(w, 97.5))


def _fit_record(cfg: dict) -> dict:
    return {"params": cfg["params"], "target": cfg["target"], "best_iteration": cfg["best_iteration"]}


def _make(name: str, cfg: dict, feats: list[str]):
    params = dict(cfg["params"])
    if name in LINEAR_MODELS:
        params["feats"] = feats
    if name == "Random Forest":
        params["oob_score"] = True               # out-of-bag error estimate (bagging)
    model = MODEL_CLASSES[name](name=name, params=params, target=cfg["target"])
    model.best_iteration = cfg["best_iteration"]            # fixed from validation
    return model


def _load_dev(names: list[str], feats: list[str]):
    """Development data (train + validation).  Only the 500k subsample rows when every model to fit
    is a subsample model."""
    sub = subsample_index(split_size("dev"), C.SLOW_MODEL_SUBSAMPLE)
    if all(n in SUBSAMPLE_MODELS for n in names):
        X, md = load_split("dev", feats, rows=sub)
        sub = np.arange(len(sub))
    else:
        X, md = load_split("dev", feats)
    return X, md["y"].to_numpy(np.float64), md["scale"].to_numpy(np.float64), sub


def _fit_and_save(name, cfg, feats, Xdev, ydev, sdev, sub):
    model = _make(name, cfg, feats)
    idx = sub if name in SUBSAMPLE_MODELS else slice(None)
    model.fit(Xdev[idx], ydev[idx], sdev[idx])
    model.train_rows_ = int(len(sub) if name in SUBSAMPLE_MODELS else len(ydev))
    joblib.dump(model, FINAL_DIR / f"{_slug(name)}.joblib")
    (FINAL_DIR / f"{_slug(name)}.json").write_text(json.dumps(
        {**_fit_record(cfg), "train_rows": model.train_rows_, "fit_seconds": model.fit_seconds}, indent=2))
    return model


def _saved_ok(name: str, cfg: dict) -> bool:
    """A saved fit is used only if it was fitted with exactly the chosen configuration."""
    rec, path = FINAL_DIR / f"{_slug(name)}.json", FINAL_DIR / f"{_slug(name)}.joblib"
    if not (rec.exists() and path.exists()):
        return False
    r = json.loads(rec.read_text())
    return {k: r.get(k) for k in ("params", "target", "best_iteration")} == json.loads(json.dumps(_fit_record(cfg)))


def fit_only(names: list[str]) -> None:
    """Refit chosen configurations on development data and save them (no test-window data is read)."""
    best = json.loads(BEST_FILE.read_text())
    feats = all_features()
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    names = [n for n in names if n not in BASELINES and not _saved_ok(n, best[n])]
    if not names:
        print("all requested models already fitted")
        return
    Xdev, ydev, sdev, sub = _load_dev(names, feats)
    for name in names:
        model = _fit_and_save(name, best[name], feats, Xdev, ydev, sdev, sub)
        print(f"{name:32s} fitted on {model.train_rows_:,} development rows in {model.fit_seconds:.1f}s", flush=True)
        del model


FIT_NEED_GB = {"Gradient Boosting": 0.5, "AdaBoost": 0.8, "Decision Tree": 0.8, "Random Forest": 1.5,
               "XGBoost": 1.2}                                  # linear / PCA models: 2.5


def fit_pool(names: list[str]) -> None:
    """--fit-only for several models side by side as threads of one process (src/jobpool.py): one shared
    copy of the development data; the same fits as one by one (fit times then share the CPU)."""
    import src.models as M
    from .jobpool import Job, run_jobs
    best = json.loads(BEST_FILE.read_text())
    feats = all_features()
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if n not in BASELINES and not _saved_ok(n, best[n])]
    if not todo:
        print("all requested models already fitted")
        return
    sub = subsample_index(split_size("dev"), C.SLOW_MODEL_SUBSAMPLE)
    if all(n in SUBSAMPLE_MODELS for n in todo):
        X, md = load_split("dev", feats, rows=sub)
        Xs, sub = X, np.arange(len(sub))
    else:
        X, md = load_split("dev", feats)
        Xs = X[sub] if any(n in SUBSAMPLE_MODELS for n in todo) else None
    y, s_ = md["y"].to_numpy(np.float64), md["scale"].to_numpy(np.float64)
    del md
    Xs_s = M._sentinel(Xs) if any(n in ("AdaBoost", "Gradient Boosting") for n in todo) else None
    print(f"development rows {len(y):,} (subsample {len(sub):,}); fitting {todo}", flush=True)

    def job(name):
        def fn():
            cfg = best[name]
            early = _from_spec(name, cfg) if name == "Gradient Boosting" else None
            if early is not None:
                early.train_rows_ = int(len(sub))
                joblib.dump(early, FINAL_DIR / f"{_slug(name)}.joblib")
                (FINAL_DIR / f"{_slug(name)}.json").write_text(json.dumps(
                    {**_fit_record(cfg), "train_rows": early.train_rows_, "fit_seconds": None,
                     "fitted_by": early.fitted_by}, indent=2))
                print(f"{name:32s} taken from the early refit (cut to {cfg['best_iteration']} stages)", flush=True)
                return
            model = _make(name, cfg, feats)
            if name in SUBSAMPLE_MODELS:
                Xf = Xs_s if name in ("AdaBoost", "Gradient Boosting") else Xs
                model.fit(Xf, y[sub], s_[sub])
                model.train_rows_ = int(len(sub))
            else:
                model.fit(X, y, s_)
                model.train_rows_ = int(len(y))
            joblib.dump(model, FINAL_DIR / f"{_slug(name)}.joblib")
            (FINAL_DIR / f"{_slug(name)}.json").write_text(json.dumps(
                {**_fit_record(cfg), "train_rows": model.train_rows_, "fit_seconds": model.fit_seconds}, indent=2))
            print(f"{name:32s} fitted on {model.train_rows_:,} development rows in {model.fit_seconds:.1f}s", flush=True)
        return fn

    order = sorted(todo, key=lambda n: ["Gradient Boosting", "AdaBoost", "Random Forest", "XGBoost", "Decision Tree"].index(n)
                   if n in FIT_NEED_GB else 9)
    jobs = [Job(f"fit {n}", n if n in FIT_NEED_GB else "linear", FIT_NEED_GB.get(n, 2.5), job(n)) for n in order]
    errors = run_jobs(jobs, {})
    if errors:
        sys.exit(f"fit pool finished with errors: {errors}")


SPEC_DIR = C.MODELS_DIR / "spec"


def spec_fit(name: str = "Gradient Boosting") -> None:
    """Start the final refit of a sequential boosting model before its tuning has finished: fit EVERY
    configuration of its grid on the development data with the full number of stages (no test data).
    Boosting builds its stages in a fixed order, so the first k stages of this fit are exactly the
    k-stage refit (tests/test_models_smoke.py checks this); fit_pool() later keeps the chosen
    configuration, cut to the number of stages chosen on validation."""
    import src.models as M
    from .jobpool import Job, run_jobs
    from .tune import grids, target_kind
    feats = all_features()
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    grid = grids(target_kind())[name]
    todo = [i for i in range(len(grid)) if not (SPEC_DIR / f"{_slug(name)}_{i}.json").exists()]
    if not todo:
        return
    sub = subsample_index(split_size("dev"), C.SLOW_MODEL_SUBSAMPLE)
    X, md = load_split("dev", feats, rows=sub)
    y, s_ = md["y"].to_numpy(np.float64), md["scale"].to_numpy(np.float64)
    del md
    Xs = M._sentinel(X)
    del X

    def job(i):
        def fn():
            cfg = grid[i]
            model = MODEL_CLASSES[name](name=name, params={k: v for k, v in cfg.items() if k != "_target"},
                                        target=cfg.get("_target", "raw"))
            model.fit(Xs, y, s_)
            joblib.dump(model, SPEC_DIR / f"{_slug(name)}_{i}.joblib")
            (SPEC_DIR / f"{_slug(name)}_{i}.json").write_text(json.dumps(
                {"config": cfg, "fit_seconds_all_stages": model.fit_seconds}, indent=2, default=float))
        return fn

    errors = run_jobs([Job(f"{name} configuration {i} (all stages)", name, 0.6, job(i)) for i in todo],
                      {name: len(todo)})
    if errors:
        sys.exit(f"spec fit errors: {errors}")


def _from_spec(name: str, cfg: dict):
    """The chosen configuration's early refit (spec_fit), cut to the chosen number of stages, or None."""
    want = {**{k: v for k, v in cfg["params"].items()}, "_target": cfg["target"]}
    for js in sorted(SPEC_DIR.glob(f"{_slug(name)}_*.json")):
        rec = json.loads(js.read_text())
        if json.loads(json.dumps(rec["config"])) != json.loads(json.dumps(want)):
            continue
        model = joblib.load(js.with_suffix(".joblib"))
        k = cfg["best_iteration"]
        est = model.est
        if k and k < est.n_estimators_:
            est.estimators_, est.train_score_ = est.estimators_[:k], est.train_score_[:k]
            est.n_estimators_ = est.n_estimators = k
        model.best_iteration = k
        model.params = dict(cfg["params"])
        model.fit_seconds = float("nan")          # timed separately on the laptop (time_refit)
        model.fitted_by = "early refit of every configuration (all stages), cut to the chosen stages"
        return model
    return None


def time_refit(name: str = "Gradient Boosting") -> None:
    """Refit the chosen configuration on the laptop the normal way, only to TIME it (Analysis C), and check
    that it predicts exactly like the saved final model; the measured time goes into efficiency_final.csv."""
    import src.models as M
    best = json.loads(BEST_FILE.read_text())
    feats = all_features()
    sub = subsample_index(split_size("dev"), C.SLOW_MODEL_SUBSAMPLE)
    X, md = load_split("dev", feats, rows=sub)
    y, s_ = md["y"].to_numpy(np.float64), md["scale"].to_numpy(np.float64)
    Xs = M._sentinel(X)
    del X
    model = _make(name, best[name], feats)
    model.fit(Xs, y, s_)
    saved = joblib.load(FINAL_DIR / f"{_slug(name)}.joblib")
    chk = np.arange(0, len(y), 25)
    same = bool(np.array_equal(model.predict(Xs[chk], s_[chk]), saved.predict(Xs[chk], s_[chk])))
    print(f"{name}: laptop refit {model.fit_seconds:.1f}s; predictions identical to the saved model: {same}", flush=True)
    if not same:
        sys.exit("the timed refit differs from the saved model")
    rec_path = FINAL_DIR / f"{_slug(name)}.json"
    rec = json.loads(rec_path.read_text())
    rec["fit_seconds"] = model.fit_seconds
    rec_path.write_text(json.dumps(rec, indent=2, default=float))
    eff = C.RESULTS / "efficiency_final.csv"
    if eff.exists():
        e = pd.read_csv(eff)
        e.loc[e["model"] == name, "fit_seconds"] = round(model.fit_seconds, 2)
        e.to_csv(eff, index=False)


def main(allow_rerun: bool = False, reason: str = "") -> None:
    if RUN_LOG.exists() and not allow_rerun:
        sys.exit("Test window already used (see results/test_run_log.json). "
                 "Re-run only with --allow-rerun \"<reason>\" (no model choices may change).")
    best = json.loads(BEST_FILE.read_text())
    missing = [m for m in MODEL_ORDER if m not in best]
    if missing:
        sys.exit(f"Tuning incomplete, missing: {missing}")
    feats = all_features()
    p = load_protocol()
    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    saved = {n: _saved_ok(n, best[n]) for n in MODEL_ORDER if n not in BASELINES}
    todo = [n for n, ok in saved.items() if not ok]
    print(f"saved fits used: {[n for n, ok in saved.items() if ok]} | refitting now: {todo}", flush=True)
    Xdev = ydev = sdev = sub = None
    if todo:
        Xdev, ydev, sdev, sub = _load_dev(todo, feats)
    Xte, mte = load_split("test", feats)
    Xfu, mfu = load_split("future", feats)
    ste, sfu = mte["scale"].to_numpy(np.float64), mfu["scale"].to_numpy(np.float64)
    rng = np.random.default_rng(C.SEED)
    n_time = min(100_000, len(Xte))              # inference timed on (up to) 100k test rows, reported per 100k
    timing_idx = np.sort(rng.choice(len(Xte), n_time, replace=False))
    print(f"dev rows {split_size('dev'):,} | test rows {len(Xte):,} (evaluated {int(mte['eval'].sum()):,}) | "
          f"future rows {len(Xfu):,}", flush=True)

    tp = mte[["sid", C.SERIES_ID, C.DATE, "y", "scale", "warehouse", "L1", "L2", "name",
              "availability_t", "eval"]].copy()
    fp = mfu[["sid", C.SERIES_ID, C.DATE, "scale", "warehouse", "L1", "L2", "name"]].copy()
    eff_rows = []
    for name in MODEL_ORDER:
        cfg = best[name]
        if name in BASELINES:
            model = _make(name, cfg, feats)
            cols = [feats.index(f) for f in model.feature_order]
            pred_te = model.predict(Xte[:, cols], ste)
            pred_fu = model.predict(Xfu[:, cols], sfu)
            Xt = Xte[timing_idx][:, cols]
            train_rows = 0
        else:
            model = (joblib.load(FINAL_DIR / f"{_slug(name)}.joblib") if saved[name]
                     else _fit_and_save(name, cfg, feats, Xdev, ydev, sdev, sub))
            pred_te = model.predict(Xte, ste)
            pred_fu = model.predict(Xfu, sfu)
            Xt = Xte[timing_idx]
            train_rows = model.train_rows_
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            model.predict(Xt, ste[timing_idx])
            times.append(time.perf_counter() - t0)
        tp[name] = pred_te.astype(np.float32)
        fp[name] = pred_fu.astype(np.float32)
        size = model.size_bytes()
        if name in BASELINES:
            joblib.dump(model, FINAL_DIR / f"{_slug(name)}.joblib")
        eff = {"model": name, "train_rows": train_rows, "fit_seconds": round(model.fit_seconds, 2),
               "inference_seconds_per_100k": round(float(np.median(times)) * 100_000 / n_time, 4),
               "size_MB": round(size / 1e6, 3), **model.complexity()}
        eff_rows.append(eff)
        ev = tp["eval"].to_numpy()
        print(f"{name:32s} test WAPE {forecast_metrics(tp.loc[ev, 'y'], pred_te[ev])['WAPE']:.4f} "
              f"| fit {model.fit_seconds:7.1f}s | size {size / 1e6:8.2f} MB", flush=True)
        pd.DataFrame(eff_rows).to_csv(C.RESULTS / "efficiency_final.csv", index=False)
        del model

    del Xdev

    tp.to_parquet(TEST_PRED_FILE, index=False)
    fp.to_parquet(FUTURE_PRED_FILE, index=False)
    evaluate(tp, best)
    log = json.loads(RUN_LOG.read_text()) if RUN_LOG.exists() else {"runs": []}
    log["runs"].append({"utc": datetime.utcnow().isoformat(timespec="seconds"),
                        "test_window": [p.test_start, p.test_end], "n_test": p.n_test,
                        "models": MODEL_ORDER, "reason": reason or "first and only planned test run",
                        "fitted_beforehand_on_development_data": [n for n, ok in saved.items() if ok]})
    RUN_LOG.write_text(json.dumps(log, indent=2))


def evaluate(tp: pd.DataFrame, best: dict) -> None:
    """All test metrics from the saved predictions (no refitting, no choices)."""
    vp = pd.read_parquet(VAL_PRED_FILE)
    ev = tp["eval"].to_numpy()
    te = tp[ev].reset_index(drop=True)
    y = te["y"].to_numpy(np.float64)
    rows, cost_rows, mults = [], [], {}
    for name in MODEL_ORDER:
        yhat = te[name].to_numpy(np.float64)
        fm = forecast_metrics(y, yhat)
        lo, hi = bootstrap_wape(te, name)
        r = {"model": name, "val_WAPE": best[name]["val_WAPE"], **{f"test_{k}": v for k, v in fm.items()},
             "test_WAPE_CI95_low": lo, "test_WAPE_CI95_high": hi}
        mults[name] = {}
        for cu, co in C.COST_RATIOS:
            tag = f"{cu:g}:{co:g}"
            m = fit_multiplier(vp["y"], vp[name], cu, co)                    # chosen on VALIDATION
            seg = fit_segment_multipliers(vp["y"], vp[name], vp["L1"], cu, co)
            mults[name][tag] = {"global": m, "per_L1": seg}
            for pol, q in (("P0 q=y_hat", yhat), ("P1 q=m*y_hat", q_from_multiplier(yhat, m)),
                           ("P1s q=m_L1*y_hat", apply_segment_multipliers(yhat, te["L1"], seg))):
                sm = stocking_metrics(y, q, cu, co)
                cost_rows.append({"model": name, "cost_ratio": tag, "c_under": cu, "c_over": co,
                                  "policy": pol, **sm})
                if (cu, co) == (C.C_UNDER, C.C_OVER):
                    short = pol.split()[0]
                    r[f"NSC_{short}"] = sm["NSC"]
                    r[f"fill_rate_{short}"] = sm["fill_rate"]
                    r[f"overstock_rate_{short}"] = sm["overstock_rate"]
            if (cu, co) == (C.C_UNDER, C.C_OVER):
                r["multiplier_m"] = m
        rows.append(r)
    met = pd.DataFrame(rows)
    met.to_csv(C.RESULTS / "test_metrics.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(C.RESULTS / "test_nsc_by_cost.csv", index=False)
    (C.RESULTS / "policy_multipliers.json").write_text(json.dumps(mults, indent=2, default=float))
    cols = ["model", "val_WAPE", "test_WAPE", "test_WAPE_CI95_low", "test_WAPE_CI95_high", "test_Bias",
            "NSC_P0", "NSC_P1", "NSC_P1s", "multiplier_m"]
    print(met[cols].round(4).to_string(index=False))
    write_decisions(tp, best, mults)


def write_decisions(tp: pd.DataFrame, best: dict, mults: dict) -> None:
    """The deliverable of PDF s.2: y_hat and q for every series and every test day (and the 14 future days).

    The model is the one with the lowest VALIDATION WAPE (choosing it on test would be test-set selection);
    q_safety_margin uses the safety margin m chosen on validation for the primary cost ratio."""
    ml = [m for m in MODEL_ORDER if m not in BASELINES]
    chosen = min(ml, key=lambda m: best[m]["val_WAPE"])
    m = mults[chosen][f"{C.C_UNDER:g}:{C.C_OVER:g}"]["global"]
    note = {"model_selected_on_validation": chosen, "multiplier_m": m, "c_under": C.C_UNDER, "c_over": C.C_OVER}
    out = tp[[C.SERIES_ID, "sid", C.DATE, "warehouse", "name", "L1", "eval", "y"]].rename(
        columns={"y": "actual_units", "eval": "evaluated_row"})
    out["y_hat"] = tp[chosen].round(4)
    out["q_equal_y_hat"] = out["y_hat"]
    out["q_safety_margin"] = (tp[chosen] * m).round(4)
    out.to_csv(C.RESULTS / "stocking_decisions_test.csv", index=False)
    fp = pd.read_parquet(FUTURE_PRED_FILE)
    fut = fp[[C.SERIES_ID, "sid", C.DATE, "warehouse", "name", "L1"]].copy()
    fut["decided_at_end_of"] = (pd.to_datetime(fut[C.DATE]) - pd.Timedelta(days=C.HORIZON)).dt.date
    fut["y_hat"] = fp[chosen].round(4)
    fut["q_equal_y_hat"] = fut["y_hat"]
    fut["q_safety_margin"] = (fp[chosen] * m).round(4)
    fut.to_csv(C.RESULTS / "stocking_plan_next14days.csv", index=False)
    (C.RESULTS / "stocking_decisions_note.json").write_text(json.dumps(note, indent=2, default=float))
    print(f"decisions written with {chosen} (selected on validation), m = {m:.3f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    allow = "--allow-rerun" in args
    reason = args[args.index("--allow-rerun") + 1] if allow and len(args) > args.index("--allow-rerun") + 1 else ""
    if "--spec-fit" in args:
        spec_fit(args[args.index("--spec-fit") + 1])
    elif "--time-refit" in args:
        time_refit(args[args.index("--time-refit") + 1])
    elif "--fit-pool" in args:
        fit_pool(args[args.index("--fit-pool") + 1:])
    elif "--fit-only" in args:
        fit_only(args[args.index("--fit-only") + 1:])
    elif "--evaluate-only" in args:
        evaluate(pd.read_parquet(TEST_PRED_FILE), json.loads(BEST_FILE.read_text()))
    else:
        main(allow, reason)
