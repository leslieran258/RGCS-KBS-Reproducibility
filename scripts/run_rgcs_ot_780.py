"""Run RGCS-OT (alpha_out=0) on all 780 cap-3 instances using lossless hash-indexed FastStageProblem.
Compares directly against frozen 'stage' (RGCS) results in results_planning_cap3/raw_test.csv.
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
sys.path.insert(0, str(OUT_DIR))

import run_planning_cap3 as core
from relational_planning_v51 import Policy as BasePolicy
from run_fast_rgcs_benchmark import FastStageProblem


class FastRGCSOTProblem(FastStageProblem):
    def pair_potential(self, traces, outside):
        return 0.0

    def optimize(self, knowledge=True, budget=512):
        self.group_surrogates = 0
        if not knowledge:
            return super().optimize(False, budget)
        from relational_planning_v4 import RestrictedRollout as PairProblem
        best, value = PairProblem.optimize(self, True, budget // 2)
        if not self.ids:
            return best, value
        selected = [self.traces[i][j] for i, j in enumerate(best)]
        moves = []
        for group in self.cohorts(best):
            baseline = [selected[i] for i in group]
            reference = self.local_value(baseline)
            common = set(self.options[group[0]])
            for i in group[1:]:
                common &= set(self.options[i])
            for option in sorted(common):
                indices = [self.options[i].index(option) for i in group]
                if all(best[i] == j for i, j in zip(group, indices)):
                    continue
                traces = [self.traces[i][j] for i, j in zip(group, indices)]
                gain = self.local_value(traces) - reference
                moves.append((gain, group, indices))
        for _, group, indices in sorted(moves, key=lambda x: (-x[0], x[1], x[2])):
            if self.evaluations >= budget:
                break
            candidate = list(best)
            for i, j in zip(group, indices):
                candidate[i] = j
            score = self.score(candidate)
            if score > value + 1e-9:
                best, value = candidate, score
        return best, score if False else value


class FastRGCSOTPolicy(BasePolicy):
    def __init__(self, budget=512):
        super().__init__("relation_rollout", budget)
        self.problem_class = lambda env: FastRGCSOTProblem(env, "stage")


def run_one(s):
    env = core.factory(s)
    pol = FastRGCSOTPolicy(budget=512)
    score = 0.0
    while not env.done:
        a = pol.action(env)
        _, r, _, _ = env.step(a)
        score += float(r.sum())
    return {
        "suite": s["suite"],
        "fleet": s["fleet"],
        "family": s["family"],
        "setting": s["setting"],
        "instance_seed": s["seed"],
        "objective_ot": float(score),
    }


def main():
    selected = core.settings()
    tasks = [dict(s, seed=s["seed_base"] + i) for s in selected for i in range(20)]
    print(f"Running RGCS-OT on {len(tasks)} instances...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for idx, fut in enumerate(as_completed([ex.submit(run_one, t) for t in tasks]), 1):
            rows.append(fut.result())
            if idx % 100 == 0 or idx == len(tasks):
                print(f"Completed {idx}/{len(tasks)} in {time.perf_counter()-t0:.1f}s", flush=True)

    df_ot = pd.DataFrame(rows)
    df_ot.to_csv(OUT_DIR / "rgcs_ot_780.csv", index=False)

    r1 = pd.read_csv(GNN_DIR / "results_planning_cap3" / "raw_test.csv")
    keys = ["suite", "fleet", "family", "setting", "instance_seed"]
    st = r1[r1["method"] == "stage"].set_index(keys)
    ot = df_ot.set_index(keys)
    dj = (st["objective"] - ot.loc[st.index, "objective_ot"]).values
    w = int((dj > 1e-6).sum())
    t = int((np.abs(dj) <= 1e-6).sum())
    l = int((dj < -1e-6).sum())
    rng = np.random.default_rng(2026101503)
    idx = rng.integers(0, len(dj), size=(10000, len(dj)))
    means = dj[idx].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    summary = {"W": w, "T": t, "L": l, "mean_dJ": round(float(dj.mean()), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)}
    (OUT_DIR / "rgcs_ot_780_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== 780-INSTANCE RGCS vs RGCS-OT: W/T/L={w}/{t}/{l}, Mean dJ={dj.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] ===")


if __name__ == "__main__":
    main()
