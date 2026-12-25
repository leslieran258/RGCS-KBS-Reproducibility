"""Run fairness-hardened SA+Init and TS+Init (shared exact 5-in-1 P_tau^init, B_tau=512)
on the 40 Panel B large-fleet non-saturated instances (N in {100, 200}, wait_low + demand_bursty).
Compares directly against RGCS results in stress_probe_results.csv.
"""
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

if "openpyxl" not in sys.modules:
    _ox = types.ModuleType("openpyxl")
    _ox.Workbook = object
    _ox.load_workbook = None
    sys.modules["openpyxl"] = _ox

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_planning_cap3 as core
from run_sa_ts_init import InitMetaPolicy

OUT_DIR = Path(__file__).resolve().parent.parent / "results"


def run_one(task):
    s, algo = task
    env = core.factory(s)
    pol = InitMetaPolicy(algo=algo, budget=512, seed=s["seed"])
    sc = 0.0
    while not env.done:
        a = pol.action(env)
        _, r, _, _ = env.step(a)
        sc += float(r.sum())
    return {
        "fleet": s["fleet"],
        "setting": s["setting"],
        "seed": s["seed"],
        "algo": algo,
        "objective": float(sc),
        "med_t": float(np.median(pol.step_times)) if pol.step_times else 0.0,
    }


def main():
    by_key = {(s["fleet"], s["family"], s["setting"]): s for s in core.settings()}
    base_wl = by_key[(20, "operational", "wait_low")]
    base_bu = by_key[(20, "operational", "demand_bursty")]
    tasks = []
    for fl in [100, 200]:
        for name, base in [("wait_low", base_wl), ("demand_bursty", base_bu)]:
            for i in range(10):
                s = dict(base, fleet=fl, setting=name, seed=base["seed_base"] + fl * 100 + i)
                for algo in ["sa_init", "ts_init"]:
                    tasks.append((s, algo))
    print(f"Running {len(tasks)} Panel B SA+Init / TS+Init tasks...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for idx, fut in enumerate(as_completed([ex.submit(run_one, t) for t in tasks]), 1):
            rows.append(fut.result())
            if idx % 20 == 0 or idx == len(tasks):
                print(f"Completed {idx}/{len(tasks)} in {time.perf_counter()-t0:.1f}s", flush=True)

    df_new = pd.DataFrame(rows)
    df_new.to_csv(OUT_DIR / "panelB_sa_ts_init.csv", index=False)

    pb = pd.read_csv(OUT_DIR / "stress_probe_results.csv")
    pb512 = pb[pb["budget"] == 512][["fleet", "setting", "seed", "rgcs"]].set_index(["fleet", "setting", "seed"])
    rng = np.random.default_rng(2026101503)
    for algo in ["sa_init", "ts_init"]:
        sub = df_new[df_new["algo"] == algo].set_index(["fleet", "setting", "seed"]).loc[pb512.index]
        dr = (pb512["rgcs"] - sub["objective"]).values
        w, t, l = int((dr > 1e-6).sum()), int((np.abs(dr) <= 1e-6).sum()), int((dr < -1e-6).sum())
        idx = rng.integers(0, len(dr), size=(10000, len(dr)))
        lo, hi = float(np.percentile(dr[idx].mean(axis=1), 2.5)), float(np.percentile(dr[idx].mean(axis=1), 97.5))
        print(f"Panel B RGCS vs {algo:8s}: W/T/L={w:2d}/{t:2d}/{l:2d}, mean_dJ={dr.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], med_t={sub['med_t'].median():.2f}s")


if __name__ == "__main__":
    main()
