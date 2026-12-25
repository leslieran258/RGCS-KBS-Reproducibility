"""Run CCG (current) and CCG-OT (current_no_outsider) on all 780 cap-3 instances
and compute exact W/T/L, Mean dJ, and 95% paired bootstrap CIs for Table 2.
"""
import json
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

GNN_DIR = Path(__file__).resolve().parent.parent / "src"
OUT_DIR = Path(__file__).resolve().parent.parent / "results"
sys.path.insert(0, str(GNN_DIR))

import run_planning_cap3 as core
from planning_cap3_simplified import Policy as SimplPolicy


def run_one(s):
    res = {
        "suite": s["suite"],
        "fleet": s["fleet"],
        "family": s["family"],
        "setting": s["setting"],
        "instance_seed": s["seed"],
    }
    for mode, col in [("current", "obj_ccg"), ("current_no_outsider", "obj_ccg_ot")]:
        env = core.factory(s)
        pol = SimplPolicy(mode=mode, budget=512)
        sc = 0.0
        while not env.done:
            a = pol.action(env)
            _, r, _, _ = env.step(a)
            sc += float(r.sum())
        res[col] = float(sc)
    return res


def stats_ci(dj):
    w = int((dj > 1e-6).sum())
    t = int((np.abs(dj) <= 1e-6).sum())
    l = int((dj < -1e-6).sum())
    rng = np.random.default_rng(2026101503)
    idx = rng.integers(0, len(dj), size=(10000, len(dj)))
    means = dj[idx].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {"W": w, "T": t, "L": l, "mean_dJ": round(float(dj.mean()), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)}


def main():
    selected = core.settings()
    tasks = [dict(s, seed=s["seed_base"] + i) for s in selected for i in range(20)]
    print(f"Running CCG & CCG-OT on {len(tasks)} instances...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for idx, fut in enumerate(as_completed([ex.submit(run_one, t) for t in tasks]), 1):
            rows.append(fut.result())
            if idx % 100 == 0 or idx == len(tasks):
                print(f"Completed {idx}/{len(tasks)} in {time.perf_counter()-t0:.1f}s", flush=True)

    df_ccg = pd.DataFrame(rows)
    df_ccg.to_csv(OUT_DIR / "ccg_780.csv", index=False)

    r1 = pd.read_csv(GNN_DIR / "results_planning_cap3" / "raw_test.csv")
    keys = ["suite", "fleet", "family", "setting", "instance_seed"]
    st = r1[r1["method"] == "stage"].set_index(keys)
    cc = df_ccg.set_index(keys).loc[st.index]

    s1 = stats_ci((st["objective"] - cc["obj_ccg"]).values)
    s2 = stats_ci((cc["obj_ccg"] - cc["obj_ccg_ot"]).values)
    out = {"rgcs_vs_ccg": s1, "ccg_vs_ccg_ot": s2}
    (OUT_DIR / "ccg_780_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("RGCS vs CCG   :", s1)
    print("CCG vs CCG-OT :", s2)


if __name__ == "__main__":
    main()
