"""Analysis A -- Feature Analysis & Ablation Studies (2 marks).

All experiments run on the VALIDATION window (feature choices must never use the test
window, PDF s.4).  Every implemented model is trained on the SAME training rows (at most a
300k-row random sample of the training window) under each feature configuration, with lighter (but
fixed) settings than the main benchmark so that ~150 fits are affordable; the comparison
between configurations is what matters.

Configurations
  full                          all model features (117)
  leave-one-group-out (8)       drop one feature group
  forward build-up (6)          lags -> +rolling -> +calendar/events -> +price/promo
                                -> +outcome-like lagged -> +static (-> +hierarchy = full)
  PCA k = 5, 10, 20, 40         model trained on the first k principal components (dimensionality reduction)
  top-k = 5, 10, 20, 40         the k features with the largest Random-Forest importance
                                (total reduction of the squared-error split criterion; feature selection)
  LASSO-selected                features whose LASSO weight is non-zero (L1 sparsity = feature selection)
  horizon h = 1, 7, 14, 21, 28  the whole feature set rebuilt with a different information lead time
                                (h < 14 is INVALID for the task: it measures what the 14-day rule costs)

Run:  python -m analyses.ablation [groups | logo forward] [importance pca topk lasso horizon_build horizon]
      (resumable; results/ablation.csv).  ROHLIK_ABL_MODELS="AdaBoost,Gradient Boosting" restricts a
      process to some models, so the single-threaded models can run side by side with the others;
      every result row is appended under a file lock.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

from src import config as C
from src.dataset import all_features, load_split, split_size, subsample_index
from src.features import load_groups
from src.metrics import wape
from src.models import (AdaBoost, DecisionTree, GradientBoosting, LassoModel, LinearModel, LinearPrep,
                        PCARegression, RandomForest, XGBoost)
from src.tune import _locked

OUT = C.RESULTS / "ablation.csv"
IMP_OUT = C.RESULTS / "feature_importance.csv"
LASSO_OUT = C.RESULTS / "lasso_selection.json"
N_SUB = 300_000
HORIZONS = [1, 7, 14, 21, 28]
MODELS = ["Linear regression", "Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting", "XGBoost"]
_sel = os.environ.get("ROHLIK_ABL_MODELS")
ACTIVE = [m for m in MODELS if not _sel or m in _sel.split(",")]       # models run by this process


def _append_row(row: dict) -> None:
    """Re-read results/ablation.csv under the lock, add one row, write back."""
    with _locked():
        cur = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
        pd.concat([cur, pd.DataFrame([row])], ignore_index=True).to_csv(OUT, index=False)


def _best():
    return json.loads((C.RESULTS / "best_configs.json").read_text())


def light_models() -> dict:
    """Fixed, lighter settings (identical for every configuration); each model keeps the target
    transform and loss it won with in tuning (src/tune.py)."""
    best = _best()

    def tgt(name):
        return best[name]["target"]

    def prm(name, key, default):
        return best[name]["params"].get(key, default)

    return {
        "Linear regression": lambda f: LinearModel("Linear regression", {"feats": f},
                                                   target=tgt("Linear regression (no PCA)")),
        "Decision Tree": lambda f: DecisionTree("Decision Tree", dict(best["Decision Tree"]["params"]),
                                                target=tgt("Decision Tree")),
        "Random Forest": lambda f: RandomForest("Random Forest", {"n_estimators": 100, "max_samples": 0.5,
                                                                  "max_features": 0.33, "min_samples_split": 50},
                                                target=tgt("Random Forest")),
        "AdaBoost": lambda f: AdaBoost("AdaBoost", {"max_depth": 8, "n_estimators": 50, "learning_rate": 0.5,
                                                    "loss": "linear", "_eval_every": 50}, target=tgt("AdaBoost")),
        "Gradient Boosting": lambda f: GradientBoosting(
            "GB", {"n_estimators": 150, "learning_rate": 0.1, "max_depth": 6, "max_features": 0.5,
                   "loss": prm("Gradient Boosting", "loss", "squared_error"), "_eval_every": 150},
            target=tgt("Gradient Boosting")),
        "XGBoost": lambda f: XGBoost(
            "XGB", {"n_estimators": 1000, "learning_rate": 0.1, "max_depth": 8, "reg_lambda": 1.0,
                    "objective": prm("XGBoost", "objective", "reg:squarederror"), "early_stopping_rounds": 50},
            target=tgt("XGBoost")),
    }


class PCAFeatures:
    """Data matrix (LinearPrep: centred, standardised) -> first k principal components;
    fitted on the training subsample only."""

    def __init__(self, feats, k):
        self.feats, self.k = feats, k

    def fit(self, X):
        from sklearn.decomposition import PCA
        self.prep = LinearPrep(self.feats).fit(X)
        self.pca = PCA(self.k, random_state=C.SEED).fit(self.prep.transform(X))
        return self

    def transform(self, X):
        return self.pca.transform(self.prep.transform(X)).astype(np.float32)


def configs(groups: dict) -> list[tuple[str, str, list[str]]]:
    allf = [f for g in groups.values() for f in g]
    out = [("full", "full", allf)]
    for g in groups:
        out.append((f"drop {g}", "leave-one-group-out", [f for f in allf if f not in groups[g]]))
    order = ["lags", "rolling", ("calendar", "events"), "price_promo", "outcome_lagged", "static"]
    cur, names = [], []
    for step in order:
        step = step if isinstance(step, tuple) else (step,)
        for g in step:
            cur = cur + groups[g]
        names.append("+".join(step))
        out.append(("forward: " + " + ".join(names), "forward", list(cur)))
    return out


def run_fit(model_fn, feats, Xtr, ytr, str_, Xva, yva, sva):
    m = model_fn(feats)
    t0 = time.perf_counter()
    m.fit(Xtr, ytr, str_, Xva, yva, sva)
    vpb = getattr(m, "val_pred_best", None)
    pred = m.T.inv(vpb, sva) if vpb is not None else m.predict(Xva, sva)
    return wape(yva, pred), time.perf_counter() - t0, m


def main(parts=("groups", "pca", "topk", "lasso", "horizon")):
    if "pool" in parts:
        return pool_main(parts)
    if "XGBoost" in ACTIVE:
        import src.models as M
        print(f"XGBoost device: {M.use_gpu_for_xgboost()}", flush=True)
    groups = load_groups()
    allf = all_features()
    sub = subsample_index(split_size("train"), N_SUB, seed=7)
    if "horizon_build" in parts:
        build_horizon_features()
    if not any(x in parts for x in ("groups", "logo", "forward", "importance", "pca", "topk", "lasso", "horizon")):
        return
    Xtr, mtr = load_split("train", allf, rows=sub, order="F")       # only the 300k subsample rows
    ytr, str_ = mtr["y"].to_numpy(np.float64), mtr["scale"].to_numpy(np.float64)
    Xva, mva = load_split("val", allf)
    ev = mva["eval"].to_numpy()
    Xva, mva = np.asfortranarray(Xva[ev]), mva[ev].reset_index(drop=True)
    yva, sva = mva["y"].to_numpy(np.float64), mva["scale"].to_numpy(np.float64)
    res = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["config", "type", "model"])
    done = set(zip(res["config"], res["model"]))
    models = light_models()
    col = {f: i for i, f in enumerate(allf)}

    def record(cfg, typ, mname, n_feat, score, secs):
        _append_row({"config": cfg, "type": typ, "model": mname, "n_features": n_feat,
                     "val_WAPE": score, "fit_seconds": round(secs, 1)})
        done.add((cfg, mname))
        print(f"{cfg:55s} {mname:20s} WAPE {score:.4f} ({secs:.0f}s)", flush=True)

    def run_config(cfg, typ, feats):
        idx = [col[f] for f in feats]
        for mname in ACTIVE:
            if (cfg, mname) in done:
                continue
            s, secs, m = run_fit(models[mname], feats, Xtr[:, idx], ytr, str_, Xva[:, idx], yva, sva)
            if cfg == "full" and mname == "Random Forest" and not IMP_OUT.exists():
                save_importance(m, feats, groups)
            record(cfg, typ, mname, len(feats), s, secs)

    for cfg, typ, feats in configs(groups):           # "logo" = full + leave-one-group-out, "forward" = build-up
        if "groups" in parts or (typ == "forward" and "forward" in parts) or (typ != "forward" and "logo" in parts):
            run_config(cfg, typ, feats)

    if "importance" in parts and not IMP_OUT.exists():   # Random Forest on all features -> importance ranking
        run_config("full", "full", allf)

    if "pca" in parts:
        bestpcr = _best()["PCA + Linear regression"]["target"] if "Linear regression" in ACTIVE else None
        for k in (5, 10, 20, 40):
            cfg = f"PCA k={k}"
            if all((cfg, m) in done for m in ACTIVE):
                continue
            pf = PCAFeatures(allf, k).fit(Xtr)
            Ptr, Pva = pf.transform(Xtr), pf.transform(Xva)
            evr = float(pf.pca.explained_variance_ratio_.sum())
            for mname in ACTIVE:
                if (cfg, mname) in done:
                    continue
                if mname == "Linear regression":       # = principal component regression
                    fn = lambda f, k=k: PCARegression("PCR", {"feats": allf, "n_components": k}, target=bestpcr)
                    s, secs, _ = run_fit(fn, allf, Xtr, ytr, str_, Xva, yva, sva)
                else:
                    s, secs, _ = run_fit(models[mname], [f"pc{i}" for i in range(k)], Ptr, ytr, str_, Pva, yva, sva)
                record(cfg, f"PCA (explained variance {evr:.2f})", mname, k, s, secs)

    if "topk" in parts:
        if not IMP_OUT.exists() and "Random Forest" in ACTIVE:
            run_config("full", "full", allf)
        while not IMP_OUT.exists():          # written by the process that runs Random Forest
            time.sleep(60)
        imp = pd.read_csv(IMP_OUT).query("level == 'feature'").sort_values("importance", ascending=False)
        ranking = imp["name"].tolist()
        for k in (5, 10, 20, 40):
            run_config(f"top-{k} features", "feature selection (RF importance)", ranking[:k])

    if "lasso" in parts:
        feats = lasso_selection(allf, Xtr, ytr, str_)
        run_config(f"LASSO-selected ({len(feats)} features)", "feature selection (LASSO)", feats)

    if "horizon" in parts:
        del Xtr, Xva
        horizon_experiment(sub, models, done, record)


# ------------------------------------------------------------------ shared-memory pool (same fits, side by side)
POOL_SLOTS = {"Gradient Boosting": 4, "AdaBoost": 4, "Decision Tree": 2, "Random Forest": 2,
              "XGBoost": 1, "Linear regression": 1, "prep": 1}
EXTRA_GB = {"Gradient Boosting": 0.15, "AdaBoost": 0.35, "Decision Tree": 0.1, "Random Forest": 0.5,
            "XGBoost": 0.4, "Linear regression": 1.8}
PREP_GB = 1.8          # LASSO selection / principal components: standardised float64 copy of the 300k rows


def pool_main(parts) -> None:
    """Every (configuration, model) fit of the requested parts as jobs of one process (src/jobpool.py).
    `pool` = groups + pca + topk + lasso; `pool horizon` = the lead-time experiment."""
    import threading
    from types import SimpleNamespace
    import src.models as M
    from src.jobpool import Job, run_jobs
    if "XGBoost" in ACTIVE:
        print(f"XGBoost device: {M.use_gpu_for_xgboost()}", flush=True)
    groups = load_groups()
    allf = all_features()
    sub = subsample_index(split_size("train"), N_SUB, seed=7)
    res = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["config", "type", "model"])
    done = set(zip(res["config"], res["model"]))
    models = light_models()
    lock = threading.Lock()
    contexts, users = {}, {}

    def ctx(h: int):
        """Data for lead time h (14 = the main feature set), loaded once and shared by its jobs."""
        with lock:
            if h not in contexts:
                gh = groups if h == 14 else json.loads((C.RESULTS / f"feature_groups_h{h}.json").read_text())
                feats = [f for g in gh.values() for f in g]
                Xtr, mtr = load_split("train", feats, path=_horizon_path(h), rows=sub, order="F")
                Xva, mva = load_split("val", feats, path=_horizon_path(h))
                ev = mva["eval"].to_numpy()
                Xva, mva = np.asfortranarray(Xva[ev]), mva[ev].reset_index(drop=True)
                contexts[h] = SimpleNamespace(
                    feats=feats, col={f: i for i, f in enumerate(feats)}, Xtr=Xtr, Xva=Xva,
                    Xtr_s=M._sentinel(Xtr), Xva_s=M._sentinel(Xva),
                    ytr=mtr["y"].to_numpy(np.float64), str_=mtr["scale"].to_numpy(np.float64),
                    yva=mva["y"].to_numpy(np.float64), sva=mva["scale"].to_numpy(np.float64))
            return contexts[h]

    def release(h: int):
        with lock:
            users[h] -= 1
            if users[h] == 0 and h != 14:
                contexts.pop(h, None)

    def record(cfg, typ, mname, n_feat, score, secs):
        _append_row({"config": cfg, "type": typ, "model": mname, "n_features": n_feat,
                     "val_WAPE": score, "fit_seconds": round(secs, 1)})
        with lock:
            done.add((cfg, mname))
        print(f"{cfg:55s} {mname:20s} WAPE {score:.4f} ({secs:.0f}s)", flush=True)

    def arrays(d, feats, mname):
        tr, va = (d.Xtr_s, d.Xva_s) if mname in ("AdaBoost", "Gradient Boosting") else (d.Xtr, d.Xva)
        if len(feats) == len(d.feats):
            return tr, va                                   # all features: no copy
        idx = [d.col[f] for f in feats]
        return tr[:, idx], va[:, idx]

    imp_ready, lasso_ready = threading.Event(), threading.Event()
    if IMP_OUT.exists():
        imp_ready.set()
    shared = {}
    jobs = []

    def need(n_feat, mname):          # free memory (GB) a job needs: its copies of the columns + the model
        return 0.0031 * n_feat + EXTRA_GB.get(mname, 0.3)

    def fit_job(cfg, typ, mname, feats_fn, h=14, pca_k=None):
        def fn():
            try:
                d = ctx(h)
                feats = feats_fn()
                if pca_k is not None:                       # first k principal components
                    if mname == "Linear regression":        # = principal component regression
                        bestpcr = _best()["PCA + Linear regression"]["target"]
                        f2 = lambda f, k=pca_k: PCARegression("PCR", {"feats": allf, "n_components": k}, target=bestpcr)
                        s_, secs, _ = run_fit(f2, allf, d.Xtr, d.ytr, d.str_, d.Xva, d.yva, d.sva)
                    else:
                        Ptr, Pva, evr = shared[f"pca{pca_k}"]
                        s_, secs, _ = run_fit(models[mname], [f"pc{i}" for i in range(pca_k)], Ptr, d.ytr, d.str_,
                                              Pva, d.yva, d.sva)
                    record(cfg, f"PCA (explained variance {shared[f'pca{pca_k}'][2]:.2f})", mname, pca_k, s_, secs)
                    return
                Xtr, Xva = arrays(d, feats, mname)
                s_, secs, m = run_fit(models[mname], feats, Xtr, d.ytr, d.str_, Xva, d.yva, d.sva)
                if cfg == "full" and mname == "Random Forest" and not IMP_OUT.exists():
                    save_importance(m, feats, groups)
                    imp_ready.set()
                del m
                record(cfg, typ, mname, len(feats), s_, secs)
            finally:
                if cfg == "full" and mname == "Random Forest":
                    imp_ready.set()
                release(h)
        return fn

    added = set()

    def add(cfg, typ, mname, feats_fn, n_feat, h=14, wait=(), pca_k=None):
        if (cfg, mname) in done or (cfg, mname) in added:
            return
        added.add((cfg, mname))
        users[h] = users.get(h, 0) + 1
        jobs.append(Job(f"{cfg} | {mname}", mname, need(n_feat, mname), fit_job(cfg, typ, mname, feats_fn, h, pca_k),
                        list(wait)))

    if "pool" in parts and "horizon" not in parts:
        # 1. Random Forest on all features first: its importance ranking defines the top-k configurations
        add("full", "full", "Random Forest", lambda: allf, len(allf))
        # 2. the LASSO selection and the principal components (memory-heavy preparation, one at a time)
        def lasso_prep():
            try:
                d = ctx(14)
                shared["lasso"] = lasso_selection(allf, d.Xtr, d.ytr, d.str_)
            finally:
                lasso_ready.set()
        jobs.append(Job("LASSO selection", "prep", PREP_GB, lasso_prep))
        pca_ready = {}
        for k in (5, 10, 20, 40):
            ev_k = threading.Event()
            pca_ready[k] = ev_k
            def pca_prep(k=k, ev_k=ev_k):
                try:
                    d = ctx(14)
                    pf = PCAFeatures(allf, k).fit(d.Xtr)
                    shared[f"pca{k}"] = (pf.transform(d.Xtr), pf.transform(d.Xva),
                                         float(pf.pca.explained_variance_ratio_.sum()))
                finally:
                    ev_k.set()
            if not all((f"PCA k={k}", m) in done for m in ACTIVE):
                jobs.append(Job(f"PCA k={k} components", "prep", PREP_GB, pca_prep))
            else:
                ev_k.set()
        # 3. all fits; slow single-threaded boosting fits are admitted first
        order = sorted(ACTIVE, key=lambda m: ["AdaBoost", "Gradient Boosting", "Random Forest", "Decision Tree",
                                              "XGBoost", "Linear regression"].index(m))
        for cfg, typ, feats in configs(groups):
            for mname in order:
                add(cfg, typ, mname, (lambda f=feats: f), len(feats))
        for k in (5, 10, 20, 40):
            for mname in order:
                add(f"PCA k={k}", "pca", mname, lambda: allf, k if mname != "Linear regression" else len(allf),
                    wait=[pca_ready[k]], pca_k=k)
        if not imp_ready.is_set() and "Random Forest" not in ACTIVE:
            print("no feature importance yet: top-k configurations skipped", flush=True)
        else:
            for k in (5, 10, 20, 40):
                def topk(k=k):
                    imp = pd.read_csv(IMP_OUT).query("level == 'feature'").sort_values("importance", ascending=False)
                    return imp["name"].tolist()[:k]
                for mname in order:
                    add(f"top-{k} features", "feature selection (RF importance)", mname, topk, k, wait=[imp_ready])
        n_sel = len(json.loads(LASSO_OUT.read_text())["selected"]) if LASSO_OUT.exists() else None
        for mname in order:
            cfg_name = (lambda: f"LASSO-selected ({len(shared['lasso'])} features)")
            if n_sel is not None and (f"LASSO-selected ({n_sel} features)", mname) in done:
                continue
            users[14] = users.get(14, 0) + 1
            def lasso_fit(mname=mname):
                try:
                    d = ctx(14)
                    feats = shared["lasso"]
                    Xtr, Xva = arrays(d, feats, mname)
                    s_, secs, _ = run_fit(models[mname], feats, Xtr, d.ytr, d.str_, Xva, d.yva, d.sva)
                    record(f"LASSO-selected ({len(feats)} features)", "feature selection (LASSO)", mname,
                           len(feats), s_, secs)
                finally:
                    release(14)
            jobs.append(Job(f"LASSO-selected | {mname}", mname, need(len(allf), mname), lasso_fit, [lasso_ready]))

    if "horizon" in parts:
        for h in HORIZONS:
            if h != 14 and not _horizon_path(h).exists():
                print(f"features for h={h} not built: run `horizon_build` first", flush=True)
                continue
            cfg = f"horizon h={h}" + (" (INVALID: < 14)" if h < 14 else (" (the rule)" if h == 14 else ""))
            n_feat = len(allf)
            for mname in ACTIVE:
                add(cfg, "lead time (horizon)", mname,
                    (lambda h=h: list(ctx(h).feats)), n_feat + (0 if h in contexts else 360), h=h)

    print(f"{len(jobs)} jobs", flush=True)
    cap = int(os.environ.get("ROHLIK_POOL_CAP", "99"))     # e.g. 2 on a shared machine
    errors = run_jobs(jobs, {g: min(n, cap) for g, n in POOL_SLOTS.items()})
    if errors:
        sys.exit(f"ablation pool finished with errors: {errors}")


def save_importance(rf: RandomForest, feats: list[str], groups: dict) -> None:
    """Random-Forest importance = total reduction of the squared-error split criterion achieved
    by splits on each feature, averaged over trees and normalised to sum to 1."""
    imp = pd.Series(rf.est.feature_importances_, index=feats)
    rows = [{"level": "feature", "name": f, "importance": float(v)} for f, v in imp.items()]
    for g, fl in groups.items():
        rows.append({"level": "group", "name": g, "importance": float(imp[[f for f in fl if f in imp]].sum())})
    pd.DataFrame(rows).to_csv(IMP_OUT, index=False)


def lasso_selection(allf, Xtr, ytr, str_) -> list[str]:
    """Fit LASSO (alpha chosen in tuning) on the standardised data matrix; keep every original
    feature whose weight -- or the weight of its missing-value indicator / one-hot column -- is non-zero."""
    if LASSO_OUT.exists():
        return json.loads(LASSO_OUT.read_text())["selected"]
    cfg = _best()["LASSO regression"]
    m = LassoModel("LASSO", {"feats": allf, "alpha": cfg["params"]["alpha"]}, target=cfg["target"])
    m.fit(Xtr, ytr, str_)
    names = m.prep.names()
    nz = np.abs(m.est.coef_) > 1e-12
    keep = set()
    for n, z in zip(names, nz):
        if not z:
            continue
        base = n[len("missing("):-1] if n.startswith("missing(") else n.split("=")[0]
        keep.add(base)
    selected = [f for f in allf if f in keep]
    LASSO_OUT.write_text(json.dumps({"alpha": cfg["params"]["alpha"], "n_inputs": len(names),
                                     "n_nonzero_weights": int(nz.sum()), "selected": selected,
                                     "dropped": [f for f in allf if f not in keep]}, indent=2))
    print(f"LASSO keeps {len(selected)} of {len(allf)} features ({int(nz.sum())} non-zero weights)", flush=True)
    return selected


def _horizon_path(h: int):
    return C.DATA_PROCESSED / f"features_h{h}.parquet"


def build_horizon_features(hs=None) -> None:
    """Rebuild the whole feature set with lead time h (memory-heavy: run alone)."""
    from src.data import load_long
    from src.features import build_features, fit_encoders, write_parquet
    from src.protocol import compute_protocol
    for h in (hs or HORIZONS):
        path = _horizon_path(h)
        if h == 14 or path.exists():
            continue
        print(f"building features with lead time h={h}", flush=True)
        df = load_long()
        p = compute_protocol(df)
        enc = fit_encoders(df, pd.Timestamp(p.test_start))
        cols, groups_h = build_features(df, h, enc)
        del df
        write_parquet(cols, path)
        del cols
        (C.RESULTS / f"feature_groups_h{h}.json").write_text(json.dumps(groups_h))


def horizon_experiment(sub, models, done, record):
    for h in HORIZONS:
        cfg = f"horizon h={h}" + (" (INVALID: < 14)" if h < 14 else (" (the rule)" if h == 14 else ""))
        if all((cfg, m) in done for m in ACTIVE):
            continue
        path = _horizon_path(h)
        if h != 14 and not path.exists():
            build_horizon_features([h])
        gh = json.loads((C.RESULTS / f"feature_groups_h{h}.json").read_text()) if h != 14 else load_groups()
        feats = [f for g in gh.values() for f in g]
        Xtr, mtr = load_split("train", feats, path=path, rows=sub, order="F")
        ytr, str_ = mtr["y"].to_numpy(np.float64), mtr["scale"].to_numpy(np.float64)
        Xva, mva = load_split("val", feats, path=path)
        ev = mva["eval"].to_numpy()
        Xva, mva = np.asfortranarray(Xva[ev]), mva[ev].reset_index(drop=True)
        yva, sva = mva["y"].to_numpy(np.float64), mva["scale"].to_numpy(np.float64)
        for mname in ACTIVE:
            if (cfg, mname) in done:
                continue
            s, secs, _ = run_fit(models[mname], feats, Xtr, ytr, str_, Xva, yva, sva)
            record(cfg, "lead time (horizon)", mname, len(feats), s, secs)
        del Xtr, Xva


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("groups", "pca", "topk", "lasso", "horizon_build", "horizon"))
