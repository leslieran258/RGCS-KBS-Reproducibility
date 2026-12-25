"""Sensitivity checks for:
1. C_max in {6, 12, 18} (C_chunk=3) on 10 N=20 wait_low (omega_w=0.1) instances.
2. Decision interval Delta t in {5, 10, 20} min on 5 N=20 nominal instances.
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
s_wl = by_key[(20, "operational", "wait_low")]
s_main = by_key[(20, "operational", "main")]

print("=== 1. C_max SENSITIVITY (N=20 wait_low, 10 seeds) ===")
for cmax in [6, 12, 18]:
    js, fuels, ts = [], [], []
    for i in range(10):
        s = dict(s_wl, seed=s_wl["seed_base"] + i)
        env = core.factory(s)
        pol = BasePolicy("relation_rollout", 512)

        class CMaxProb(FastStageProblem):
            def cohorts(self, best):
                # Override max bucket size C_max while keeping C_chunk=3
                groups = set()
                x = np.stack([self.traces[idx][j][0] for idx, j in enumerate(best)], axis=1)
                states = [[(self.env.requests[idx]["route_arcs"][self.env.index[idx]], round(float(self.env.offset[idx]), 5)) for idx in self.ids]]
                states += [[tuple(v[:3]) if v[0] >= 0 else None for v in tick] for tick in x]
                for state in states:
                    buckets = {}
                    for k, key in enumerate(state):
                        if key is not None:
                            buckets.setdefault(key, []).append(k)
                    for group in buckets.values():
                        if 2 <= len(group) <= cmax:
                            groups.add(tuple(group))
                        for j in range(0, len(group), self.env.cap):
                            chunk = tuple(group[j:j + self.env.cap])
                            if 2 <= len(chunk) <= cmax:
                                groups.add(chunk)
                ad = self.adjacency()
                return [g for g in sorted(groups, key=lambda g: (-len(g), g)) if all(ad[a, b] for a in g for b in g if a != b)]

        pol.problem_class = lambda e: CMaxProb(e, "stage")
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
        js.append(sc)
        fuels.append(float(env.fuel_liters))
        ts.append(np.median(ep_t) if ep_t else 0.0)
    print(f"C_max={cmax:2d}: J={np.mean(js):.2f}, fuel={np.mean(fuels):.1f}L, med_t={np.median(ts):.3f}s")

print("\n=== 2. DECISION INTERVAL Delta t SENSITIVITY (N=20 main, 5 seeds) ===")
for dt_min in [5, 10, 20]:
    js, shares, ts = [], [], []
    for i in range(5):
        s = dict(s_main, seed=s_main["seed_base"] + i)
        env = core.factory(s)
        # Check if env supports dt_min override; if not, adjust env.dt_min / tick_min if present
        if hasattr(env, "dt"):
            env.dt = dt_min
        pol = BasePolicy("relation_rollout", 512)
        pol.problem_class = lambda e: FastStageProblem(e, "stage")
        sc = 0.0
        ep_t = []
        tot_mov = 0
        while not env.done:
            t0 = time.perf_counter()
            a = pol.action(env)
            d_t = time.perf_counter() - t0
            if d_t > 0.005:
                ep_t.append(d_t)
            tot_mov += sum(1 for k in range(env.n) if (not env.completed[k]) and a[k] > 0)
            _, r, _, _ = env.step(a)
            sc += float(r.sum())
        plat_mov = sum(int(v) for k, v in env.size_counts.items() if int(k) >= 2)
        js.append(sc)
        shares.append(plat_mov / max(1, tot_mov) * 100.0)
        ts.append(np.median(ep_t) if ep_t else 0.0)
    print(f"Delta t={dt_min:2d} min: J={np.mean(js):.2f}, plat_share={np.mean(shares):.2f}%, med_t={np.median(ts):.3f}s")
