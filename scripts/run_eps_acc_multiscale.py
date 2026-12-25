"""Multi-scale epsilon_acc sensitivity check at N=50 (nominal) and N=100 (wait_low), 5 seeds each."""
import sys
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    s, eps = task
    env = core.factory(s)
    pol = BasePolicy("relation_rollout", 512)

    class EpsProb(FastStageProblem):
        def optimize(self, knowledge=True, budget=512):
            self.group_surrogates = 0
            if not self.ids:
                return [], 0.0
            best = self.solo()
            value = self.score(best)
            for mode in [4, 5]:
                cand = [opts.index((mode, 0, 0, 0)) for opts in self.options]
                sc = self.score(cand)
                if sc > value + eps:
                    best, value = cand, sc
            for speed in [60.0, 80.0, 100.0]:
                cand = [min([j for j, o in enumerate(opts) if o[0] < 4],
                            key=lambda j: abs(self.env.speeds[opts[j][0]] - speed) + 1000 * (opts[j][1] + opts[j][2] + opts[j][3]))
                        for opts in self.options]
                sc = self.score(cand)
                if sc > value + eps:
                    best, value = cand, sc
            for _, idx_i, idx_j in self.ranked_moves(best, knowledge):
                if self.evaluations >= budget // 2:
                    break
                cand = best.copy(); cand[idx_i] = idx_j; sc = self.score(cand)
                if sc > value + eps:
                    best, value = cand, sc
            for a, b in self.pairs(knowledge):
                for option in sorted(set(self.options[a]) & set(self.options[b])):
                    if self.evaluations >= budget // 2:
                        break
                    cand = best.copy(); cand[a] = self.options[a].index(option); cand[b] = self.options[b].index(option)
                    sc = self.score(cand)
                    if sc > value + eps:
                        best, value = cand, sc
            selected = [self.traces[idx][j] for idx, j in enumerate(best)]
            inc_buckets = self._build_buckets(selected)
            moves = []
            def fast_pp(traces, gset):
                if len(gset) == len(self.ids):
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
                return 0.4 / len(traces) * tot
            for group in self.cohorts(best):
                gset = set(group)
                baseline = [selected[idx] for idx in group]
                ref = self.local_value(baseline) + fast_pp(baseline, gset)
                common = set(self.options[group[0]])
                for idx in group[1:]:
                    common &= set(self.options[idx])
                for option in sorted(common):
                    indices = [self.options[idx].index(option) for idx in group]
                    if all(best[idx] == j for idx, j in zip(group, indices)):
                        continue
                    traces = [self.traces[idx][j] for idx, j in zip(group, indices)]
                    moves.append((self.local_value(traces) + fast_pp(traces, gset) - ref, group, indices))
            for _, group, indices in sorted(moves, key=lambda x: (-x[0], x[1], x[2])):
                if self.evaluations >= budget:
                    break
                cand = best.copy()
                for idx, j in zip(group, indices):
                    cand[idx] = j
                sc = self.score(cand)
                if sc > value + eps:
                    best, value = cand, sc
            return best, value

    pol.problem_class = lambda e: EpsProb(e, "stage")
    sc = 0.0
    while not env.done:
        a = pol.action(env)
        _, r, _, _ = env.step(a)
        sc += float(r.sum())
    return s["fleet"], s["setting"], eps, float(sc)


def main():
    by_key = {(s["fleet"], s["family"], s["setting"]): s for s in core.settings()}
    s50 = by_key[(50, "operational", "fleet_50")]
    s100_wl = dict(by_key[(20, "operational", "wait_low")], fleet=100, setting="wait_low")
    tasks = []
    for base, off in [(s50, 0), (s100_wl, 10000)]:
        for i in range(5):
            s = dict(base, seed=base["seed_base"] + off + i)
            for eps in [1e-9, 1e-3, 1e-1, 1.0]:
                tasks.append((s, eps))
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(run_one, t) for t in tasks]):
            rows.append(fut.result())
    import pandas as pd
    df = pd.DataFrame(rows, columns=["fleet", "setting", "eps", "J"])
    print(df.groupby(["fleet", "setting", "eps"])["J"].mean().round(2))


if __name__ == "__main__":
    main()
