"""Analysis C -- Model Efficiency Analysis (2 marks).

1. Cost of the FINAL models (refit on all development data, src/final.py):
   training time, inference time per 100k rows (median of 3), model size (pickled
   bytes), complexity (trees / nodes / leaves / depth / parameters) and test WAPE.
2. Scaling experiment (validation window): every model trained on 50k, 100k, 200k rows
   and the whole training window with its tuned configuration and a fixed
   number of iterations -> accuracy and training time as a function of data size.
   Within one size every model sees the same rows (a fair comparison).
3. Parallelism: Random Forest (trees are independent -> parallel, bagging) and XGBoost re-timed
   with 1 thread on all training rows.  Boosting is sequential across trees; only the split search
   inside one tree can be parallelised.

Run:  python -m analyses.efficiency [scaling scaling_full threads]
      ROHLIK_EFF_MODELS="AdaBoost,Gradient Boosting" / ROHLIK_EFF_SIZES="1000000" restrict the scaling
      part to some models / training-set sizes, so single-threaded fits can run side by side; rows are
      appended under a file lock.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

from src import config as C
from src.dataset import all_features, load_split, split_size, subsample_index
from src.metrics import wape
from src.models import BASELINES, LINEAR_MODELS, MODEL_CLASSES
from src.tune import _locked

SCALE_OUT = C.RESULTS / "efficiency_scaling.csv"
THREAD_OUT = C.RESULTS / "efficiency_threads.csv"
SIZES = [50_000, 100_000, 200_000]     # + the 400k training sample (the tuning run), see scaling_full
# The full-training-window point is the tuning run of each model's chosen configuration (identical
# parameters and data; its fit time includes the early-stopping patience rounds) -> not refitted here.
SLOW = {"AdaBoost", "Gradient Boosting"} | set(LINEAR_MODELS)
# models whose tuning ran on the college GPU server (identical results, different hardware): their tuning-run
# time is not shown next to the laptop timings
ELSEWHERE = {"AdaBoost", "Gradient Boosting"}
SLOW_MAX = 1_000_000                                        # cap for single-threaded / memory-bound models


def hardware() -> dict:
    import os
    import psutil
    cpu = "unknown"
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "ram_GB": round(psutil.virtual_memory().total / 1e9, 1),
            "python": platform.python_version(), "os": platform.platform()}


def make(name, best, feats, threads=None):
    cfg = best[name]
    params = dict(cfg["params"])
    if name in LINEAR_MODELS:
        params["feats"] = feats
    if threads is not None:
        if name == "Random Forest":
            pass
        elif name == "XGBoost":
            params["n_jobs"] = threads
    m = MODEL_CLASSES[name](name=name, params=params, target=cfg["target"])
    m.best_iteration = cfg["best_iteration"]
    return m


def _append_row(row: dict) -> None:
    with _locked():
        cur = pd.read_csv(SCALE_OUT) if SCALE_OUT.exists() else pd.DataFrame()
        pd.concat([cur, pd.DataFrame([row])], ignore_index=True).to_csv(SCALE_OUT, index=False)


def scaling(only=None, size_sel=None):
    best = json.loads((C.RESULTS / "best_configs.json").read_text())
    feats = all_features()
    n_tr = split_size("train")
    names = [n for n in MODEL_CLASSES if n not in BASELINES and (not only or n in only)]
    sizes = [z for z in SIZES if (not size_sel or z in size_sel)
             and any(n not in SLOW or z <= SLOW_MAX for n in names)]
    idxs = {size: subsample_index(n_tr, size, seed=11) for size in sizes}
    union = np.unique(np.concatenate(list(idxs.values())))       # load only the rows any size needs
    Xtr, mtr = load_split("train", feats, rows=union)
    ytr, s_tr = mtr["y"].to_numpy(np.float64), mtr["scale"].to_numpy(np.float64)
    del mtr
    Xva, mva = load_split("val", feats)
    ev = mva["eval"].to_numpy()
    Xva, yva, sva = Xva[ev], mva["y"].to_numpy(np.float64)[ev], mva["scale"].to_numpy(np.float64)[ev]
    del mva
    res = pd.read_csv(SCALE_OUT) if SCALE_OUT.exists() else pd.DataFrame(columns=["model", "train_rows"])
    done = set(zip(res["model"], res["train_rows"]))
    for size in sizes:
        pos = np.searchsorted(union, idxs[size])                  # positions of this subsample in `union`
        for name in MODEL_CLASSES:
            if name in BASELINES or (only and name not in only):
                continue
            if name in SLOW and size > SLOW_MAX:
                continue
            if (name, size) in done:
                continue
            m = make(name, best, feats)
            m.fit(Xtr[pos], ytr[pos], s_tr[pos])
            t0 = time.perf_counter()
            pred = m.predict(Xva, sva)
            inf = time.perf_counter() - t0
            row = {"model": name, "train_rows": size, "fit_seconds": round(m.fit_seconds, 2),
                   "val_WAPE": wape(yva, pred), "inference_seconds_val": round(inf, 2),
                   "size_MB": round(m.size_bytes() / 1e6, 3)}
            _append_row(row)
            print(row, flush=True)
            del m


EFF_SLOTS = {"Gradient Boosting": 4, "AdaBoost": 4, "Decision Tree": 4, "Random Forest": 1, "XGBoost": 1,
             "linear": 1}


def scaling_pool(only=None, size_sel=None) -> None:
    """The scaling experiment as jobs of one process (src/jobpool.py): every (model, size) fit side by side
    on one shared copy of the data.  Single-threaded models get one core each; Random Forest / XGBoost
    keep a fixed number of threads (ROHLIK_N_JOBS)."""
    import src.models as M
    from src.jobpool import Job, run_jobs
    best = json.loads((C.RESULTS / "best_configs.json").read_text())
    feats = all_features()
    n_tr = split_size("train")
    names = [n for n in MODEL_CLASSES if n not in BASELINES and (not only or n in only)]
    sizes = [z for z in SIZES if (not size_sel or z in size_sel) and any(n not in SLOW or z <= SLOW_MAX for n in names)]
    idxs = {size: subsample_index(n_tr, size, seed=11) for size in sizes}
    union = np.unique(np.concatenate(list(idxs.values())))
    Xtr, mtr = load_split("train", feats, rows=union)
    ytr, s_tr = mtr["y"].to_numpy(np.float64), mtr["scale"].to_numpy(np.float64)
    del mtr
    Xva, mva = load_split("val", feats)
    ev = mva["eval"].to_numpy()
    Xva, yva, sva = Xva[ev], mva["y"].to_numpy(np.float64)[ev], mva["scale"].to_numpy(np.float64)[ev]
    del mva
    boost = [n for n in names if n in ("AdaBoost", "Gradient Boosting")]
    if boost:
        Xtr_s, Xva_s = M._sentinel(Xtr), M._sentinel(Xva)
        if len(boost) == len(names):            # only boosting models: the copies with missing values are not needed
            Xtr, Xva = Xtr_s, Xva_s
    else:
        Xtr_s = Xva_s = None
    res = pd.read_csv(SCALE_OUT) if SCALE_OUT.exists() else pd.DataFrame(columns=["model", "train_rows"])
    done = set(zip(res["model"], res["train_rows"]))

    def job(name, size):
        def fn():
            pos = np.searchsorted(union, idxs[size])
            tr, va = (Xtr_s, Xva_s) if name in ("AdaBoost", "Gradient Boosting") else (Xtr, Xva)
            m = make(name, best, feats)
            m.fit(tr[pos], ytr[pos], s_tr[pos])
            t0 = time.perf_counter()
            pred = m.predict(va, sva)
            inf = time.perf_counter() - t0
            row = {"model": name, "train_rows": size, "fit_seconds": round(m.fit_seconds, 2),
                   "val_WAPE": wape(yva, pred), "inference_seconds_val": round(inf, 2),
                   "size_MB": round(m.size_bytes() / 1e6, 3)}
            _append_row(row)
            print(row, flush=True)
        return fn

    jobs = []
    # the biggest (slowest) fits first; the memory-heavy linear models last, so they never hold up the others
    for name, size in sorted(((n, z) for z in sizes for n in names), key=lambda t: (t[0] in LINEAR_MODELS, -t[1])):
        if True:
            if (name, size) in done or (name in SLOW and size > SLOW_MAX):
                continue
            grp = "linear" if name in LINEAR_MODELS else name
            gb = 0.0047 * size / 10_000 * (12 if name in LINEAR_MODELS else 1) + 0.3
            jobs.append(Job(f"{name} @ {size:,}", grp, gb, job(name, size)))
    print(f"{len(jobs)} jobs", flush=True)
    errors = run_jobs(jobs, EFF_SLOTS)
    if errors:
        sys.exit(f"efficiency pool finished with errors: {errors}")


def scaling_full() -> None:
    """Full-training-window point = the tuning run of each model's chosen configuration."""
    best = json.loads((C.RESULTS / "best_configs.json").read_text())
    tun = pd.read_csv(C.RESULTS / "tuning_results.csv")
    full = []
    for name, cfg in best.items():
        if name in BASELINES or name not in MODEL_CLASSES:
            continue
        r = tun[(tun["model"] == name) & np.isclose(tun["val_WAPE"], cfg["val_WAPE"])].iloc[0]
        gpu = str(r.get("device", "cpu")) == "cuda"       # XGBoost was tuned on the GPU: time not comparable
        gpu = gpu or name in ELSEWHERE                     # tuned on the other machine: time not comparable
        full.append({"model": name, "train_rows": int(r["train_rows"]),
                     "fit_seconds": np.nan if gpu else float(r["fit_seconds"]),
                     "val_WAPE": float(r["val_WAPE"]), "inference_seconds_val": np.nan, "size_MB": np.nan,
                     "source": "tuning run (full training window)" + (", other hardware: time not shown" if gpu else "")})
    with _locked():
        res = pd.read_csv(SCALE_OUT)
        res = res[~res.set_index(["model", "train_rows"]).index.isin([(f["model"], f["train_rows"]) for f in full])]
        res = pd.concat([res, pd.DataFrame(full)], ignore_index=True).sort_values(["model", "train_rows"])
        res.to_csv(SCALE_OUT, index=False)


def threads():
    best = json.loads((C.RESULTS / "best_configs.json").read_text())
    feats = all_features()
    idx = subsample_index(split_size("train"), 300_000, seed=11)
    Xs, mtr = load_split("train", feats, rows=idx, order="F")
    ys, ss = mtr["y"].to_numpy(np.float64), mtr["scale"].to_numpy(np.float64)
    rows = []
    for name in ("Random Forest", "XGBoost"):
        for th in (1, None):
            if name == "Random Forest":
                import src.models as M
                old = C.N_JOBS
                M.C.N_JOBS = 1 if th == 1 else -1
                m = make(name, best, feats)
                m.fit(Xs, ys, ss)
                M.C.N_JOBS = old
            else:
                m = make(name, best, feats, threads=th if th == 1 else None)
                m.fit(Xs, ys, ss)
            rows.append({"model": name, "threads": 1 if th == 1 else hardware()["logical_cores"],
                         "train_rows": int(len(ys)), "fit_seconds": round(m.fit_seconds, 2)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(THREAD_OUT, index=False)


def main(parts=("scaling", "scaling_full", "threads")):
    (C.RESULTS / "hardware.json").write_text(json.dumps(hardware(), indent=2))
    sel = os.environ.get("ROHLIK_EFF_MODELS")
    zs = os.environ.get("ROHLIK_EFF_SIZES")              # e.g. "1000000": one size per process
    if "scaling" in parts:
        scaling(sel.split(",") if sel else None, [int(z) for z in zs.split(",")] if zs else None)
    if "pool" in parts:
        scaling_pool(sel.split(",") if sel else None, [int(z) for z in zs.split(",")] if zs else None)
    if "scaling_full" in parts:
        scaling_full()
    if "threads" in parts:
        threads()


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("scaling", "scaling_full", "threads"))
