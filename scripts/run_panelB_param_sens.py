"""Panel B non-saturated sensitivity sweep at N=100 (5 wait_low + 5 demand_bursty = 10 instances, B_tau=512):
  - alpha_out in {0.0, 0.2, 0.4, 0.8}
  - C_max in {6, 12, 18} (C_chunk=3)
  - C_chunk in {2, 3, 4, 6} (C_max=12)
Reports mean J and median max event runtime (s).
"""
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from relational_planning_v51 import Policy as BasePolicy
from run_fast_rgcs_benchmark import FastStageProblem


def run_one(task):
    s, param, val = task
    env = core.factory(s)
    pol = BasePolicy("relation_rollout", 512)

    class PanelBSensProb(FastStageProblem):
        def cohorts(self, best):
            cmax = val if param == "c_max" else 12
            cchk = val if param == "c_chunk" else 3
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
                    for j in range(0, len(group), cchk):
                        chunk = tuple(group[j:j + cchk])
                        if 2 <= len(chunk) <= cmax:
                            groups.add(chunk)
            ad = self.adjacency()
            return [g for g in sorted(groups, key=lambda g: (-len(g), g)) if all(ad[a, b] for a in g for b in g if a != b)]

        def optimize(self, knowledge=True, budget=512):
            if param != "alpha_out":
                return super().optimize(knowledge, budget)
            self.group_surrogates = 0
            from relational_planning_v4 import RestrictedRollout as PairProblem
            best, value = PairProblem.optimize(self, True, budget // 2)
            if not self.ids:
                return best, value
            selected = [self.traces[i][j] for i, j in enumerate(best)]
            inc_buckets = self._build_buckets(selected)
            moves = []
            def fast_pp(traces, gset):
                if val == 0.0 or len(gset) == len(self.ids):
                    return 0.0
                tot = 0.0
                for arr, _ in traces:
                    for k in np.nonzero(arr[:, 0] >= 0)[0]:
                        row = arr[k]
                        bkt = inc_buckets[k].get((row[0], row[1], row[2]))
                        if not bkt:
                            continue
                        tr_i, rem_i, drag_i = float(row[3]), float(row[4]), float(row[5])
                        di = max(tr_i, 1e-12)
                        for idx_m, tr_m, rem_m, drag_m in bkt:
                            if idx_m in gset:
                                continue
                            jt = rem_i if rem_i < rem_m else rem_m
                            tot += drag_i * (tr_i if tr_i < jt else jt) / di + drag_m * (tr_m if tr_m < jt else jt) / max(tr_m, 1e-12)
                return val / len(traces) * tot
            for group in self.cohorts(best):
                gset = set(group)
                baseline = [selected[i] for i in group]
                ref = self.local_value(baseline) + fast_pp(baseline, gset)
                common = set(self.options[group[0]])
                for i in group[1:]:
                    common &= set(self.options[i])
                for option in sorted(common):
                    indices = [self.options[i].index(option) for i in group]
                    if all(best[i] == j for i, j in zip(group, indices)):
                        continue
                    traces = [self.traces[i][j] for i, j in zip(group, indices)]
                    moves.append((self.local_value(traces) + fast_pp(traces, gset) - ref, group, indices))
            for _, group, indices in sorted(moves, key=lambda x: (-x[0], x[1], x[2])):
                if self.evaluations >= budget:
                    break
                cand = list(best)
                for i, j in zip(group, indices):
                    cand[i] = j
                sc = self.score(cand)
                if sc > value + 1e-9:
                    best, value = cand, sc
            return best, value

    pol.problem_class = lambda e: PanelBSensProb(e, "stage")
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
    return param, val, float(sc), float(max(ep_t) if ep_t else 0.0)


def main():
    by_key = {(s["fleet"], s["family"], s["setting"]): s for s in core.settings()}
    base_wl = by_key[(20, "operational", "wait_low")]
    base_bu = by_key[(20, "operational", "demand_bursty")]
    instances = []
    for name, base in [("wait_low", base_wl), ("demand_bursty", base_bu)]:
        for i in range(5):
            instances.append(dict(base, fleet=100, setting=name, seed=base["seed_base"] + 100 * 100 + i))

    tasks = []
    for s in instances:
        for p, vals in [("alpha_out", [0.0, 0.2, 0.4, 0.8]), ("c_max", [6, 12, 18]), ("c_chunk", [2, 3, 4, 6])]:
            for v in vals:
                tasks.append((s, p, v))
    print(f"Running {len(tasks)} Panel B N=100 sensitivity tasks...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(run_one, t) for t in tasks]):
            rows.append(fut.result())
    print(f"Done in {time.perf_counter()-t0:.1f}s", flush=True)
    df = pd.DataFrame(rows, columns=["param", "val", "J", "max_t"])
    print(df.groupby(["param", "val"]).agg(mean_J=("J", "mean"), med_max_t=("max_t", "median")).round(3))


if __name__ == "__main__":
    main()
