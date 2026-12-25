"""Multi-scale sensitivity checks at N=50 (nominal) and N=100 (wait_low)
for delta_x in {20, 40, 80} km, alpha_out in {0.0, 0.4, 0.8}, and C_max in {6, 12, 18} (5 seeds each).
"""
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def run_one(task):
    s, param, val = task
    env = core.factory(s)
    pol = BasePolicy("relation_rollout", 512)

    class SensProb(FastStageProblem):
        def adjacency(self):
            if param != "delta_x":
                return super().adjacency()
            n = len(self.ids)
            ad = np.zeros((n, n), dtype=bool)
            e = self.env
            for a in range(n):
                ia = self.ids[a]; ra = e.requests[ia]
                arca = ra["route_arcs"][e.index[ia]]; offa = float(e.offset[ia]); depa = bool(e.departed[ia])
                for b in range(a + 1, n):
                    ib = self.ids[b]; rb = e.requests[ib]
                    arcb = rb["route_arcs"][e.index[ib]]; offb = float(e.offset[ib]); depb = bool(e.departed[ib])
                    ok = ((not depa) and (not depb) and ra["origin"] == rb["origin"]) or (arca == arcb and abs(offa - offb) <= val + 1e-9)
                    ad[a, b] = ad[b, a] = ok
            return ad

        def pair_potential(self, traces, outside):
            if param != "alpha_out":
                return super().pair_potential(traces, outside)
            if val == 0.0:
                return 0.0
            return super().pair_potential(traces, outside) * (val / 0.4)

        def cohorts(self, best):
            if param != "c_max":
                return super().cohorts(best)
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
                    if 2 <= len(group) <= val:
                        groups.add(tuple(group))
                    for j in range(0, len(group), self.env.cap):
                        chunk = tuple(group[j:j + self.env.cap])
                        if 2 <= len(chunk) <= val:
                            groups.add(chunk)
            ad = self.adjacency()
            return [g for g in sorted(groups, key=lambda g: (-len(g), g)) if all(ad[a, b] for a in g for b in g if a != b)]

    pol.problem_class = lambda e: SensProb(e, "stage")
    sc = 0.0
    while not env.done:
        a = pol.action(env)
        _, r, _, _ = env.step(a)
        sc += float(r.sum())
    return s["fleet"], s["setting"], param, val, float(sc), float(env.fuel_liters)


def main():
    by_key = {(s["fleet"], s["family"], s["setting"]): s for s in core.settings()}
    s50 = by_key[(50, "operational", "fleet_50")]
    s100_wl = dict(by_key[(20, "operational", "wait_low")], fleet=100, setting="wait_low")
    tasks = []
    for base, fl, seed_off in [(s50, 50, 0), (s100_wl, 100, 10000)]:
        for i in range(5):
            s = dict(base, seed=base["seed_base"] + seed_off + i)
            for p, vals in [("delta_x", [20.0, 40.0, 80.0]), ("alpha_out", [0.0, 0.4, 0.8]), ("c_max", [6, 12, 18])]:
                for v in vals:
                    tasks.append((s, p, v))
    print(f"Running {len(tasks)} multi-scale sensitivity tasks...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(run_one, t) for t in tasks]):
            rows.append(fut.result())
    print(f"Done in {time.perf_counter()-t0:.1f}s", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows, columns=["fleet", "setting", "param", "val", "J", "fuel"])
    print(df.groupby(["fleet", "setting", "param", "val"])[["J", "fuel"]].mean().round(2))


if __name__ == "__main__":
    main()
