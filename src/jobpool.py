"""Run many independent model fits side by side as threads of ONE process.

The threads share one copy of the data, so far more fits fit into the laptop's memory than separate
processes would.  The tree / boosting libraries release Python's global interpreter lock while they
fit, so the threads really run in parallel.  Each fit is exactly the fit that would run on its own
(same data, same settings, same seed): only the scheduling changes.

  slots   : at most this many jobs of a group run at the same time
  gb      : a job starts only when this much memory (GB) is free (plus a safety headroom); job starts
            are spaced out so that each job's allocations are visible before the next one is admitted
"""
from __future__ import annotations

import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1048576
    return 0.0


class MemoryGate:
    def __init__(self, headroom: float = 0.8, ramp: float = 20.0):
        self.lock = threading.Lock()
        self.headroom, self.ramp = headroom, ramp

    def enter(self, gb: float) -> None:
        self.lock.acquire()
        while mem_available_gb() < gb + self.headroom:
            time.sleep(5)
        threading.Timer(self.ramp, self.lock.release).start()   # admit the next job a little later


@dataclass
class Job:
    name: str                          # for the log
    group: str                         # slot group (usually the model name)
    gb: float                          # free memory needed to start
    fn: Callable[[], None]
    wait: list = field(default_factory=list)     # threading.Events that must be set first


def run_jobs(jobs: list[Job], slots: dict[str, int], headroom: float = 0.8, ramp: float = 20.0) -> list:
    """Run the jobs (in list order of admission); return the list of (job name, error) that failed."""
    gate = MemoryGate(headroom, ramp)
    sem = {g: threading.Semaphore(slots.get(g, 1)) for g in {j.group for j in jobs}}
    errors = []

    def work(job: Job):
        for ev in job.wait:
            ev.wait()
        with sem[job.group]:
            gate.enter(job.gb)
            t0 = time.time()
            print(f"[{time.strftime('%H:%M')}] start {job.name}", flush=True)
            try:
                job.fn()
                print(f"[{time.strftime('%H:%M')}] done  {job.name} ({time.time() - t0:.0f}s)", flush=True)
            except Exception as e:                        # report; the other jobs continue
                traceback.print_exc()
                errors.append((job.name, repr(e)))

    with ThreadPoolExecutor(max_workers=max(len(jobs), 1)) as ex:
        list(ex.map(work, jobs))
    return errors
