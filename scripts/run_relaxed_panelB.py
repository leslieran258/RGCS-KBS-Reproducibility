"""Run RGCS-Relaxed (mode='full') vs RGCS (mode='stage') on 10 Panel B N=100 instances
(5 demand_bursty + 5 wait_low, B_tau=512) to verify solution quality and runtime speedup.
"""
import sys
import time
import types
from pathlib import Path
import numpy as np

if "openpyxl" not in sys.modules:
    _ox = types.ModuleType("openpyxl")
    _ox.Workbook = object
    _ox.load_workbook = None
    sys.modules["openpyxl"] = _ox

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_planning_cap3 as core
from relational_planning_v51 import Policy as BasePolicy
from run_fast_rgcs_benchmark import FastStageProblem

all_settings = core.settings()
by_key = {(s["fleet"], s["family"], s["setting"]): s for s in all_settings}
base_wl = by_key[(20, "operational", "wait_low")]
base_bu = by_key[(20, "operational", "demand_bursty")]

tasks = []
for name, base in [("wait_low", base_wl), ("demand_bursty", base_bu)]:
    for i in range(5):
        tasks.append(dict(base, fleet=100, setting=name, seed=base["seed_base"] + 100 * 100 + i))

j_stage, j_full, t_stage, t_full = [], [], [], []
for s in tasks:
    for mode, j_list, t_list in [("stage", j_stage, t_stage), ("full", j_full, t_full)]:
        env = core.factory(s)
        pol = BasePolicy("relation_rollout", 512)
        pol.problem_class = lambda e, m=mode: FastStageProblem(e, m)
        sc = 0.0
        ep_t = []
        while not env.done:
            t0 = time.perf_counter()
            a = pol.action(env)
            dt = time.perf_counter() - t0
            if dt > 0.005:
                ep_t.append(dt)
            _, r, _, _ = env.step(a)
            sc += float(r.sum())
        j_list.append(sc)
        t_list.append(max(ep_t) if ep_t else 0.0)

dj = np.array(j_stage) - np.array(j_full)
w, t, l = int((dj > 1e-6).sum()), int((np.abs(dj) <= 1e-6).sum()), int((dj < -1e-6).sum())
print(f"Panel B N=100 (n=10): RGCS vs RGCS-Relaxed W/T/L={w}/{t}/{l}, mean_dJ={dj.mean():+.4f}")
print(f"  RGCS max_t median={np.median(t_stage):.2f}s | RGCS-Relaxed max_t median={np.median(t_full):.2f}s ({np.median(t_full)/np.median(t_stage):.2f}x)")
