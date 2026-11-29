"""Phase 1 -- every choice is made on the VALIDATION window (the test window is never loaded).

For each model: fit each configuration of a small, documented grid on the training
window, early-stop / select the number of boosting stages on validation, and keep the
configuration with the lowest validation WAPE.  Saves:
  results/tuning_results.csv        every configuration tried (val WAPE, fit time)
  results/best_configs.json         chosen hyper-parameters + number of iterations
  results/val_predictions.parquet   validation predictions of every chosen model
                                    (used to fit the stocking policies honestly)
Hyper-parameters are the ones taught in the course: max_depth, min_samples_split,
n_estimators, max_samples, max_features (trees / Random Forest), learning rate and number of
boosting stages (boosting), alpha (Ridge / LASSO), number of principal components (PCA),
L2 penalty reg_lambda (XGBoost).

Run:  python -m src.tune [model names...]       (resumable: finished models are skipped)
      python -m src.tune --part "AdaBoost" 2      one configuration only (index into the grid), so the
      python -m src.tune --combine "AdaBoost"     configurations of a single-threaded model can run as
                                                  parallel processes; --combine then keeps the best one.
      python -m src.tune --pool "AdaBoost" "Gradient Boosting"
                                                  all remaining configurations of these models side by
                                                  side as threads of ONE process (one shared copy of the
                                                  data); each finished configuration is saved as a part,
                                                  each model is combined as soon as its parts exist.
      All routes fit exactly the same configurations on the same data and give the same result.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import config as C
from .dataset import all_features, load_split, split_size, subsample_index
from .metrics import wape
from . import models as M
from .models import LINEAR_MODELS, MODEL_CLASSES

TUNING_FILE = C.RESULTS / "tuning_results.csv"
BEST_FILE = C.RESULTS / "best_configs.json"
VAL_PRED_FILE = C.RESULTS / "val_predictions.parquet"
SUBSAMPLE_MODELS = set(MODEL_CLASSES)        # every model trains on the same 400k-row sample (config.TRAIN_SAMPLE)

import fcntl
from contextlib import contextmanager

LOCK_FILE = C.RESULTS / ".tune.lock"


@contextmanager
def _locked():
    """Exclusive lock so several tuning processes (e.g. single-threaded and multi-threaded models
    run side by side) never overwrite each other's results."""
    with open(LOCK_FILE, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _save_result(name, rows, entry, pred, base_cols):
    """Re-read every results file under the lock, add this model, write back."""
    with _locked():
        tuning = pd.read_csv(TUNING_FILE) if TUNING_FILE.exists() else pd.DataFrame(columns=["model"])
        tuning = pd.concat([tuning[tuning["model"] != name], pd.DataFrame(rows)], ignore_index=True)
        tuning.to_csv(TUNING_FILE, index=False)
        best = json.loads(BEST_FILE.read_text()) if BEST_FILE.exists() else {}
        if entry is not None:
            best[name] = entry
            BEST_FILE.write_text(json.dumps(best, indent=2, default=float))
        vp = pd.read_parquet(VAL_PRED_FILE) if VAL_PRED_FILE.exists() else base_cols.copy()
        vp[name] = pred.astype(np.float32)
        vp.to_parquet(VAL_PRED_FILE, index=False)


def _done() -> dict:
    with _locked():
        return json.loads(BEST_FILE.read_text()) if BEST_FILE.exists() else {}


def grids(kind: str = "raw") -> dict:
    """Small, documented grids.  `_target` = target transform: raw y, or z = y/scale with sample
    weight = scale.  `kind` = the transform chosen by the target experiment (validation)."""
    xgb_base = dict(n_estimators=3000, learning_rate=0.08, reg_lambda=1.0, early_stopping_rounds=150)
    return {
        "Naive (lag 14)": [{}],
        "Seasonal mean (same weekday)": [{}],
        "Linear regression (no PCA)": [{"_target": t} for t in ("raw", "z")],
        # Ridge: the first grid (1e1..1e7) had its best value at the edge (1e7), so it was widened.
        "Ridge regression": [{"alpha": a, "_target": "z"} for a in (1e1, 1e3, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10)],
        "LASSO regression": [{"alpha": a, "_target": "z"} for a in (1e-4, 1e-3, 1e-2, 1e-1)],
        "PCA + Linear regression": [{"n_components": k, "_target": t} for t in ("raw", "z")
                                    for k in (5, 10, 20, 40, 0.95)],
        "Decision Tree": [{"max_depth": d, "min_samples_split": s_, "_target": kind}
                          for d, s_ in ((12, 500), (16, 500), (20, 500), (20, 2000), (24, 2000))],
        # Random Forest: on the ~250k-row project subset, trees grown on 10% bootstrap samples (~25k rows) underfit
        # (validation WAPE above the single Decision Tree), so the grid was widened with 50% samples and both targets.
        "Random Forest": [{"n_estimators": 200, "max_samples": 0.1, "max_features": f, "min_samples_split": s_,
                           "_target": kind} for f in (0.33, 0.5) for s_ in (50, 200)]
                         + [{"n_estimators": 200, "max_samples": ms, "max_features": 0.5, "min_samples_split": 50,
                             "_target": t} for ms, t in ((0.5, "raw"), (0.5, "z"), (0.1, "raw"))],
        "AdaBoost": [{"max_depth": d, "n_estimators": 100, "learning_rate": 0.5, "loss": "linear",
                      "_eval_every": 10, "_target": t} for t in ("raw", "z") for d in (6, 10)],
        "Gradient Boosting": [dict(n_estimators=400, learning_rate=0.1, max_depth=6, max_features=0.5, loss=loss,
                                   _eval_every=20, _target=t)
                              for loss, t in (("squared_error", "raw"), ("squared_error", "z"),
                                              ("absolute_error", "z"))],
        "XGBoost": [dict(xgb_base, objective=obj, max_depth=d, _target=t)
                    for obj, t, d in (("reg:squarederror", "raw", 8), ("reg:squarederror", "z", 8),
                                      ("reg:absoluteerror", "raw", 8), ("reg:absoluteerror", "z", 8),
                                      ("reg:squarederror", kind, 10))],
    }


def _jsonable(d: dict) -> dict:
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in d.items()}


def target_kind() -> str:
    f = C.RESULTS / "target_experiment.json"
    return json.loads(f.read_text())["chosen"]["target"] if f.exists() else "raw"


def _load(todo: list[str]):
    """Training data (only the 500k subsample rows if every model to tune is a subsample model)
    and the evaluated validation rows."""
    feats = all_features()
    sub = subsample_index(split_size("train"), C.SLOW_MODEL_SUBSAMPLE)
    if all(m in SUBSAMPLE_MODELS for m in todo):
        Xtr, mtr = load_split("train", feats, rows=sub)
        sub = np.arange(len(sub))
    else:
        Xtr, mtr = load_split("train", feats)
    Xva, mva = load_split("val", feats)
    ev = mva["eval"].to_numpy()
    Xva, mva = Xva[ev], mva[ev].reset_index(drop=True)
    d = SimpleNamespace(feats=feats, Xtr=Xtr, ytr=mtr["y"].to_numpy(np.float64),
                        s_tr=mtr["scale"].to_numpy(np.float64), sub=sub, Xva=Xva,
                        yva=mva["y"].to_numpy(np.float64), s_va=mva["scale"].to_numpy(np.float64),
                        base_cols=mva[["sid", C.SERIES_ID, C.DATE, "y", "scale", "warehouse", "L1", "L2",
                                       "availability_t"]])
    del mtr
    print(f"train rows {len(d.ytr):,} (subsample {len(sub):,}) | evaluated val rows {len(d.yva):,}", flush=True)
    return d


def _fit_one(name: str, cfg: dict, kind: str, d):
    """Fit one configuration; return (result row, validation predictions, summary of the fitted model)."""
    params = {k: v for k, v in cfg.items() if k != "_target"}
    if name in LINEAR_MODELS:
        params["feats"] = d.feats
    model = MODEL_CLASSES[name](name=name, params=params, target=cfg.get("_target", kind))
    idx = d.sub if name in SUBSAMPLE_MODELS else slice(None)
    Xtr, Xva = d.Xtr, d.Xva
    if name in ("AdaBoost", "Gradient Boosting") and getattr(d, "Xtr_s", None) is not None:
        Xtr, Xva = d.Xtr_s, d.Xva_s          # shared copies with missing -> -1 (same values the model makes)
    if name.startswith(("Naive", "Seasonal")):
        cols = [d.feats.index(f) for f in model.feature_order]
        pred = model.predict(d.Xva[:, cols], d.s_va)
    else:
        model.fit(Xtr[idx] if name in SUBSAMPLE_MODELS and len(d.sub) != len(d.ytr) else Xtr,
                  d.ytr[idx], d.s_tr[idx], Xva, d.yva, d.s_va)
        vpb = getattr(model, "val_pred_best", None)
        pred = model.T.inv(vpb, d.s_va) if vpb is not None else model.predict(d.Xva, d.s_va)
    n_train = int(len(d.sub) if name in SUBSAMPLE_MODELS else len(d.ytr))
    row = {"model": name, "config": json.dumps(_jsonable({k: v for k, v in cfg.items()})),
           "val_WAPE": wape(d.yva, pred), "best_iteration": model.best_iteration,
           "fit_seconds": round(model.fit_seconds, 1), "train_rows": n_train,
           "device": getattr(model, "device", "cpu")}
    summary = SimpleNamespace(params=dict(model.params), best_iteration=model.best_iteration,
                              target=model.target, val_curve=model.val_curve, train_rows=n_train)
    del model
    gc.collect()
    return row, pred, summary      # never the fitted model itself (memory)


def _entry(best, score) -> dict:
    cfg = {k: v for k, v in best.params.items() if k != "feats"}
    return {"params": _jsonable(cfg), "best_iteration": best.best_iteration, "val_WAPE": score,
            "target": best.target, "train_rows": best.train_rows, "val_curve": best.val_curve}


def main(only: list[str] | None = None) -> None:
    kind = target_kind()
    print(f"target transform: {kind}", flush=True)
    done = _done()
    todo = [m for m in (only or list(grids(kind))) if m not in done]
    if not todo:
        print("all requested models already tuned")
        return
    if "XGBoost" in todo:
        print(f"XGBoost device: {M.use_gpu_for_xgboost()}", flush=True)
    d = _load(todo)
    for name, grid in grids(kind).items():
        if name not in todo:
            continue
        if name in _done():
            print(f"skip {name} (done)")
            continue
        rows, best_score, best, best_pred = [], np.inf, None, None
        for cfg in grid:
            row, pred, summary = _fit_one(name, cfg, kind, d)
            print(row, flush=True)
            rows.append(row)
            if row["val_WAPE"] < best_score:
                best_score, best, best_pred = row["val_WAPE"], summary, pred
        entry = _entry(best, best_score)
        _save_result(name, rows, entry, best_pred, d.base_cols)
        print(f"==> {name}: best val WAPE {best_score:.4f} with {entry['params']} (target {best.target})", flush=True)


PART_DIR = C.RESULTS / "tune_parts"


def _part_stem(name: str, i: int):
    return PART_DIR / ("".join(ch if ch.isalnum() else "_" for ch in name).lower() + f"_{i}")


def run_part(name: str, i: int) -> None:
    """Fit configuration i of the model's grid and keep its row, summary and validation predictions."""
    kind = target_kind()
    cfg = grids(kind)[name][i]
    stem = _part_stem(name, i)
    if stem.with_suffix(".json").exists():
        print(f"part {name} #{i} already done")
        return
    if name == "XGBoost":
        print(f"XGBoost device: {M.use_gpu_for_xgboost()}", flush=True)
    d = _load([name])
    row, pred, summary = _fit_one(name, cfg, kind, d)
    print(row, flush=True)
    PART_DIR.mkdir(parents=True, exist_ok=True)
    np.save(stem.with_suffix(".npy"), pred.astype(np.float64))
    stem.with_suffix(".json").write_text(json.dumps(
        {"row": row, "summary": {k: (v if k != "params" else {a: b for a, b in v.items() if a != "feats"})
                                 for k, v in vars(summary).items()}}, indent=2, default=float))


# concurrent configurations per model inside one --pool process, and models that must finish first
POOL_SLOTS = {"Gradient Boosting": 3, "AdaBoost": 4, "linear": 1,
              "Decision Tree": 5, "Random Forest": 2, "XGBoost": 1}
# memory (7.6 GB): the PCA preparation only after the boosting models, XGBoost only after the Decision Tree
POOL_AFTER: dict = {}        # with the 400k-row sample everything fits in memory side by side


def _group(name: str) -> str:
    """Slot group: the linear / PCA models (and the baselines) one at a time (float64 design matrix)."""
    return "linear" if name in LINEAR_MODELS or name in ("Naive (lag 14)", "Seasonal mean (same weekday)") else name


def pool(models: list[str]) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor
    kind = target_kind()
    todo = [m for m in models if m not in _done()]
    if not todo:
        print("all requested models already tuned")
        return
    sub_models = [m for m in todo if m in SUBSAMPLE_MODELS]
    assert not sub_models or len(sub_models) == len(todo), "a pool is either all-subsample or all-full-data"
    if "XGBoost" in todo:
        print(f"XGBoost device: {M.use_gpu_for_xgboost()}", flush=True)
    d = _load(todo)
    if any(m in ("AdaBoost", "Gradient Boosting") for m in todo):
        d.Xtr_s, d.Xva_s = M._sentinel(d.Xtr), M._sentinel(d.Xva)
    jobs = [(name, i, cfg) for name in todo for i, cfg in enumerate(grids(kind)[name])
            if not _part_stem(name, i).with_suffix(".json").exists()]
    left = {name: sum(1 for j in jobs if j[0] == name) for name in todo}
    sems = {g: threading.Semaphore(POOL_SLOTS.get(g, 1)) for g in {_group(n) for n in todo}}
    slots = {name: sems[_group(name)] for name in todo}
    finished = {name: threading.Event() for name in todo}
    for name in todo:
        if left[name] == 0:
            finished[name].set()
    lock = threading.Lock()
    errors = []

    def work(job):
        name, i, cfg = job
        try:
            for other in POOL_AFTER.get(name, []):
                if other in finished:
                    finished[other].wait()
            with slots[name]:
                t0 = time.strftime("%H:%M")
                print(f"[{t0}] start {name} #{i}", flush=True)
                row, pred, summary = _fit_one(name, cfg, kind, d)
                stem = _part_stem(name, i)
                PART_DIR.mkdir(parents=True, exist_ok=True)
                np.save(stem.with_suffix(".npy"), pred.astype(np.float64))
                stem.with_suffix(".json").write_text(json.dumps(
                    {"row": row, "summary": {k: (v if k != "params" else {a: b for a, b in v.items() if a != "feats"})
                                             for k, v in vars(summary).items()}}, indent=2, default=float))
                print(row, flush=True)
            with lock:
                left[name] -= 1
                last = left[name] == 0
            if last:
                combine(name)
                finished[name].set()
        except Exception as e:                       # report, let the other configurations continue
            import traceback
            traceback.print_exc()
            errors.append((name, i, repr(e)))
            finished[name].set()

    def cost(cfg):         # rough run-time order: deeper trees and the absolute loss are slower
        return (cfg.get("max_depth") or 0) + (8 if cfg.get("loss") == "absolute_error" else 0)

    longest_first = sorted(jobs, key=lambda j: (j[0] in POOL_AFTER, -POOL_SLOTS.get(_group(j[0]), 1), -cost(j[2])))
    with ThreadPoolExecutor(max_workers=len(jobs) or 1) as ex:
        list(ex.map(work, longest_first))
    if errors:
        sys.exit(f"pool finished with errors: {errors}")


def combine(name: str) -> None:
    """Keep the configuration with the lowest validation WAPE among the finished parts (all must exist)."""
    if name in _done():
        print(f"{name} already tuned")
        return
    kind = target_kind()
    n = len(grids(kind)[name])
    stems = [_part_stem(name, i) for i in range(n)]
    missing = [i for i, st in enumerate(stems) if not st.with_suffix(".json").exists()]
    if missing:
        sys.exit(f"{name}: parts {missing} not finished")
    parts = [json.loads(st.with_suffix(".json").read_text()) for st in stems]
    rows = [pp["row"] for pp in parts]
    b = int(np.argmin([r["val_WAPE"] for r in rows]))
    best = SimpleNamespace(**parts[b]["summary"])
    pred = np.load(stems[b].with_suffix(".npy"))
    base_cols = None
    if not VAL_PRED_FILE.exists():
        _, mva = load_split("val", all_features()[:1])
        base_cols = mva[mva["eval"].to_numpy()].reset_index(drop=True)[
            ["sid", C.SERIES_ID, C.DATE, "y", "scale", "warehouse", "L1", "L2", "availability_t"]]
    entry = _entry(best, rows[b]["val_WAPE"])
    _save_result(name, rows, entry, pred, base_cols)
    print(f"==> {name}: best val WAPE {rows[b]['val_WAPE']:.4f} with {entry['params']} (target {best.target})",
          flush=True)


def forget(name: str) -> None:
    """Remove a model's saved tuning result so that it is tuned again (e.g. after widening its grid)."""
    with _locked():
        best = json.loads(BEST_FILE.read_text())
        best.pop(name, None)
        BEST_FILE.write_text(json.dumps(best, indent=2, default=float))
        t = pd.read_csv(TUNING_FILE)
        t[t["model"] != name].to_csv(TUNING_FILE, index=False)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--part":
        run_part(args[1], int(args[2]))
        sys.exit(0)
    if args and args[0] == "--combine":
        combine(args[1])
        sys.exit(0)
    if args and args[0] == "--pool":
        pool(args[1:])
        sys.exit(0)
    if args and args[0] == "--retune":
        for n in args[1:]:
            forget(n)
        args = args[1:]
    main(args or None)
