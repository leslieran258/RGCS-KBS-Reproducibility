"""Independent external optimization baselines (SA and TS) under identical search space P_i(tau),
constraints, online information disclosure, and evaluation budget B_tau = 512.
Both start from the standard rolling-horizon reference rule b (no RGCS 5-in-1 initialization).
"""
import json
import math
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
from planning_v51_knowledge_ablation import Problem as StageProblem
from relational_planning_v51 import Policy as BasePolicy


def default_ref_index(options_i):
    """Find the reference rule b profile (cruise==5, delay==0) or fallback to index 0."""
    for idx, opt in enumerate(options_i):
        if isinstance(opt, tuple) and len(opt) >= 2 and opt[0] == 5 and opt[1] == 0:
            return idx
    return 0


class ExternalOptProblem(StageProblem):
    def __init__(self, env, algo="sa", seed=0):
        super().__init__(env, "stage")
        self.algo = algo
        self._rng = np.random.default_rng(seed + int(env.time) * 31)

    def _propose_neighbor(self, cur):
        n = len(self.ids)
        nxt = list(cur)
        # 70% single-truck move, 30% random 2-or-3-truck coordinated move
        if n == 1 or self._rng.random() < 0.70:
            i = int(self._rng.integers(0, n))
            m = len(self.options[i])
            if m > 1:
                cand = int(self._rng.integers(0, m - 1))
                if cand >= cur[i]:
                    cand += 1
                nxt[i] = cand
            return tuple(nxt), [(i, cur[i])]
        else:
            k = 2 if (n == 2 or self._rng.random() < 0.65) else 3
            chosen = self._rng.choice(n, size=k, replace=False).tolist()
            moves = []
            for i in chosen:
                m = len(self.options[i])
                if m > 1:
                    cand = int(self._rng.integers(0, m - 1))
                    if cand >= cur[i]:
                        cand += 1
                    nxt[i] = cand
                    moves.append((i, cur[i]))
            return tuple(nxt), moves

    def optimize(self, knowledge=True, budget=512):
        self.group_surrogates = 0
        if not self.ids:
            return [], 0.0

        # Standard rolling-horizon starting point: reference rule b (no RGCS 5-in-1 init)
        cur = tuple(default_ref_index(self.options[i]) for i in range(len(self.ids)))
        cur_val = self.score(cur)
        best = cur
        best_val = cur_val

        if self.algo == "sa":
            t0, t_min = 2.0, 0.05
            steps = max(1, budget - 1)
            alpha = (t_min / t0) ** (1.0 / steps)
            temp = t0
            while self.evaluations < budget:
                nxt, _ = self._propose_neighbor(cur)
                val = self.score(nxt)
                diff = val - cur_val
                if diff > 1e-9 or self._rng.random() < math.exp(max(-50.0, diff / max(temp, 1e-6))):
                    cur, cur_val = nxt, val
                    if val > best_val + 1e-9:
                        best, best_val = nxt, val
                temp *= alpha
            return list(best), best_val

        elif self.algo == "ts":
            tabu = {}  # (truck_idx, profile_idx) -> expire_iter
            tenure = 7
            sample_size = 16
            it = 0
            while self.evaluations < budget:
                it += 1
                cand_best = None
                cand_val = -1e18
                cand_moves = None
                for _ in range(sample_size):
                    if self.evaluations >= budget:
                        break
                    nxt, moves = self._propose_neighbor(cur)
                    is_tabu = any(tabu.get((i, nxt[i]), 0) > it for i, _ in moves)
                    val = self.score(nxt)
                    # Aspiration criterion: accept tabu move if it beats global best
                    if is_tabu and val <= best_val + 1e-9:
                        continue
                    if val > cand_val:
                        cand_best, cand_val, cand_moves = nxt, val, moves
                if cand_best is not None:
                    cur, cur_val = cand_best, cand_val
                    for i, old_p in cand_moves:
                        tabu[(i, old_p)] = it + tenure
                    if cur_val > best_val + 1e-9:
                        best, best_val = cur, cur_val
            return list(best), best_val

        raise ValueError(f"Unknown algo: {self.algo}")


class ExternalOptPolicy(BasePolicy):
    def __init__(self, algo="sa", budget=512, seed=0):
        super().__init__("relation_rollout", budget)
        self.algo = algo
        self.seed = seed
        self.step_times = []
        self.problem_class = lambda env: ExternalOptProblem(env, algo=algo, seed=seed)

    def action(self, env):
        t0 = time.perf_counter()
        a = super().action(env)
        dt = time.perf_counter() - t0
        if dt > 0.005:
            self.step_times.append(dt)
        return a


def run_single(task):
    s = task["setting"]
    algo = task["algo"]
    env = core.factory(s)
    pol = ExternalOptPolicy(algo=algo, budget=512, seed=s["seed"])
    score = 0.0
    info = {}
    while not env.done:
        a = pol.action(env)
        _, reward, _, info = env.step(a)
        score += float(reward.sum())
    return {
        "fleet": s["fleet"],
        "setting": s["setting"],
        "seed": s["seed"],
        "variant": algo,
        "objective": float(score),
        "fuel_l": float(env.fuel_liters),
        "completion": float(info["completed"] / env.n),
        "time_median": float(np.median(pol.step_times)) if pol.step_times else 0.0,
    }


def main():
    all_settings = core.settings()
    by_key = {(s["fleet"], s["family"], s["setting"]): s for s in all_settings}
    ab_settings = [
        by_key[(20, "operational", "main")],
        by_key[(20, "operational", "wait_low")],
        by_key[(20, "operational", "wait_medium")],
        by_key[(50, "operational", "fleet_50")],
        by_key[(100, "operational", "fleet_100")],
    ]
    tasks = []
    for s_base in ab_settings:
        n_seeds = 10 if s_base["fleet"] <= 50 else 5
        for i in range(n_seeds):
            s = dict(s_base, seed=s_base["seed_base"] + i)
            for algo in ["sa", "ts"]:
                tasks.append({"setting": s, "algo": algo})

    print(f"Running {len(tasks)} SA/TS baseline tasks...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for idx, fut in enumerate(as_completed([ex.submit(run_single, t) for t in tasks]), 1):
            rows.append(fut.result())
            if idx % 30 == 0 or idx == len(tasks):
                print(f"Completed {idx}/{len(tasks)} in {time.perf_counter()-t0:.1f}s", flush=True)

    df_ext = pd.DataFrame(rows)
    df_ext.to_csv(OUT_DIR / "sa_ts_results.csv", index=False)

    # Merge with existing ablation_baselines results to compute exact paired stats
    df_old = pd.read_csv(OUT_DIR / "r1_results_summary.csv")
    ab = df_old[df_old["exp"] == "ablation_baselines"][["fleet", "setting", "seed", "variant", "objective", "time_median"]]
    comb = pd.concat([ab, df_ext[["fleet", "setting", "seed", "variant", "objective", "time_median"]]], ignore_index=True)
    keys = ["fleet", "setting", "seed"]
    piv = comb.pivot(index=keys, columns="variant", values="objective")
    piv_t = comb.pivot(index=keys, columns="variant", values="time_median")

    rng = np.random.default_rng(2026)
    def boot_ci(arr):
        arr = np.asarray(arr, dtype=float)
        idx = rng.integers(0, len(arr), size=(5000, len(arr)))
        means = arr[idx].mean(axis=1)
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    print("\n=== COMBINED TABLE 3 STATS (45 PAIRED INSTANCES, B_tau=512) ===")
    for v in ["sa", "ts", "init_only", "rgcs_ot", "rgcs_relaxed", "rgcs"]:
        db = piv[v] - piv["cost_aware_batch"]
        lo, hi = boot_ci(db)
        dr = piv["rgcs"] - piv[v]
        w, t, l = (dr > 1e-6).sum(), (dr.abs() <= 1e-6).sum(), (dr < -1e-6).sum()
        mt = piv_t[v].median()
        print(f"{v:14s}: dJ_vs_batch={db.mean():+6.3f} [{lo:+6.3f}, {hi:+6.3f}] | RGCS_vs_{v}: W/T/L={w:2d}/{t:2d}/{l:2d}, mean={dr.mean():+6.4f} | med_t={mt:.2f}s")


if __name__ == "__main__":
    main()
