"""Fairness-hardened SA+Init and TS+Init baselines on the exact same 45 instances (B_tau=512).
Both start from the EXACT same RGCS initialization set P_tau^init (same starting line as RGCS/Init-Only),
using the remaining budget up to B_tau=512 for SA/TS neighborhood search.
"""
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
from relational_planning_v4 import RestrictedRollout as PairProblem


class InitMetaProblem(StageProblem):
    def __init__(self, env, algo="sa_init", seed=0):
        super().__init__(env, "stage")
        self.algo = algo
        self._rng = np.random.default_rng(seed + int(env.time) * 31)

    def _propose_neighbor(self, cur):
        n = len(self.ids)
        nxt = list(cur)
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

        # Exact same 5-in-1 initialization P_tau^init as RGCS (lines 45-52 of relational_planning_v4.py)
        best = self.solo()
        best_val = self.score(best)
        for mode in [4, 5]:
            candidate = [opts.index((mode, 0, 0, 0)) for opts in self.options]
            score = self.score(candidate)
            if score > best_val + 1e-9:
                best, best_val = candidate, score
        for speed in [60.0, 80.0, 100.0]:
            candidate = [
                min(
                    [j for j, o in enumerate(opts) if o[0] < 4],
                    key=lambda j: abs(self.env.speeds[opts[j][0]] - speed) + 1000 * (opts[j][1] + opts[j][2] + opts[j][3]),
                )
                for opts in self.options
            ]
            score = self.score(candidate)
            if score > best_val + 1e-9:
                best, best_val = candidate, score
        cur = tuple(best)
        cur_val = float(best_val)
        best = cur

        rem = max(0, budget - self.evaluations)
        if rem <= 0:
            return list(best), best_val

        if self.algo == "sa_init":
            t0, t_min = 2.0, 0.05
            alpha = (t_min / t0) ** (1.0 / max(1, rem))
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

        elif self.algo == "ts_init":
            tabu = {}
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

        raise ValueError(self.algo)


class InitMetaPolicy(BasePolicy):
    def __init__(self, algo="sa_init", budget=512, seed=0):
        super().__init__("relation_rollout", budget)
        self.step_times = []
        self.problem_class = lambda env: InitMetaProblem(env, algo=algo, seed=seed)

    def action(self, env):
        t0 = time.perf_counter()
        a = super().action(env)
        dt = time.perf_counter() - t0
        if dt > 0.005:
            self.step_times.append(dt)
        return a


def run_single(task):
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
        "variant": algo,
        "objective": float(sc),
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
            for algo in ["sa_init", "ts_init"]:
                tasks.append((s, algo))

    print(f"Running {len(tasks)} SA+Init / TS+Init tasks...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for idx, fut in enumerate(as_completed([ex.submit(run_single, t) for t in tasks]), 1):
            rows.append(fut.result())
            if idx % 30 == 0 or idx == len(tasks):
                print(f"Completed {idx}/{len(tasks)} in {time.perf_counter()-t0:.1f}s", flush=True)

    df_new = pd.DataFrame(rows)
    df_new.to_csv(OUT_DIR / "sa_ts_init_results.csv", index=False)

    df_old = pd.read_csv(OUT_DIR / "r1_results_summary.csv")
    ab = df_old[df_old["exp"] == "ablation_baselines"][["fleet", "setting", "seed", "variant", "objective", "time_median"]]
    comb = pd.concat([ab, df_new], ignore_index=True)
    piv = comb.pivot(index=["fleet", "setting", "seed"], columns="variant", values="objective")
    piv_t = comb.pivot(index=["fleet", "setting", "seed"], columns="variant", values="time_median")

    rng = np.random.default_rng(2026101503)
    for v in ["sa_init", "ts_init", "rgcs"]:
        db = (piv[v] - piv["cost_aware_batch"]).values
        idx = rng.integers(0, len(db), size=(10000, len(db)))
        lo, hi = float(np.percentile(db[idx].mean(axis=1), 2.5)), float(np.percentile(db[idx].mean(axis=1), 97.5))
        dr = (piv["rgcs"] - piv[v]).values
        w, t, l = int((dr > 1e-6).sum()), int((np.abs(dr) <= 1e-6).sum()), int((dr < -1e-6).sum())
        mt = float(piv_t[v].median())
        print(f"{v:10s}: dJ_vs_batch={db.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | RGCS_vs_{v}: {w}/{t}/{l}, mean={dr.mean():+.3f} | med_t={mt:.2f}s")


if __name__ == "__main__":
    main()
