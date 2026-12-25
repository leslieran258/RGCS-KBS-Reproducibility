"""Comprehensive R1 supplementary experiments for KBS Major Revision.
Runs entirely in scripts/ without modifying original files.
"""
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

# Stub optional openpyxl imported by legacy train.py
if "openpyxl" not in sys.modules:
    _ox = types.ModuleType("openpyxl")
    _ox.Workbook = object
    _ox.load_workbook = None
    sys.modules["openpyxl"] = _ox

GNN_DIR = Path(__file__).resolve().parent.parent / "src"
OUT_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(GNN_DIR))

import run_planning_cap3 as core
from planning_v51_knowledge_ablation import Problem as StageProblem
from relational_planning_v51 import Policy as BasePolicy
from learning_development_rules import choose


class R1Problem(StageProblem):
    """Configurable problem class for R1 ablations, baselines, and sensitivity."""
    def __init__(self, env, variant="rgcs", delta_x=40.0, alpha_out=0.4, nx_round=5, seed=0):
        mode = "full" if variant == "rgcs_relaxed" else "stage"
        super().__init__(env, mode)
        self.variant = variant
        self.delta_x = float(delta_x)
        self.alpha_out = float(alpha_out)
        self.nx_round = int(nx_round)
        self._rng = np.random.default_rng(seed)

    def adjacency(self):
        # Override compatible distance delta_x (default in Spatial.adjacency is 40.0 km)
        n = len(self.ids)
        ad = np.zeros((n, n), dtype=bool)
        env = self.env
        for a in range(n):
            ia = self.ids[a]
            ra = env.requests[ia]
            arca = ra["route_arcs"][env.index[ia]]
            offa = float(env.offset[ia])
            depa = bool(env.departed[ia])
            for b in range(a + 1, n):
                ib = self.ids[b]
                rb = env.requests[ib]
                arcb = rb["route_arcs"][env.index[ib]]
                offb = float(env.offset[ib])
                depb = bool(env.departed[ib])
                ok = False
                if (not depa) and (not depb) and ra["origin"] == rb["origin"]:
                    ok = True
                elif arca == arcb and abs(offa - offb) <= self.delta_x + 1e-9:
                    ok = True
                ad[a, b] = ad[b, a] = ok
        return ad

    def pair_potential(self, traces, outside):
        if self.variant == "rgcs_ot" or self.alpha_out == 0.0:
            return 0.0
        base = super().pair_potential(traces, outside)
        # Base uses 0.4 implicitly via caller or returns raw potential; scale relative to 0.4
        return base * (self.alpha_out / 0.4)

    def cohorts(self, best):
        if self.variant == "init_only":
            return []
        if self.variant == "ls_rand":
            # Random-group local search without relational guidance
            n = len(self.ids)
            if n < 2:
                return []
            groups = set()
            # Generate random pairs and cap-3 triples
            max_groups = min(40, n * 2)
            for _ in range(max_groups):
                sz = 2 if (n < 3 or self._rng.random() < 0.6) else 3
                g = tuple(sorted(self._rng.choice(n, size=sz, replace=False).tolist()))
                groups.add(g)
            return list(groups)
        return super().cohorts(best)

    def pairs(self, knowledge):
        if self.variant == "init_only":
            return []
        if self.variant == "ls_rand":
            n = len(self.ids)
            if n < 2:
                return []
            ps = set()
            for _ in range(min(30, n * 2)):
                a, b = sorted(self._rng.choice(n, size=2, replace=False).tolist())
                ps.add((a, b))
            return list(ps)
        return super().pairs(knowledge)


class R1Policy(BasePolicy):
    def __init__(self, variant="rgcs", budget=512, delta_x=40.0, alpha_out=0.4, nx_round=5, seed=0):
        super().__init__("relation_rollout", budget)
        self.variant = variant
        self.delta_x = delta_x
        self.alpha_out = alpha_out
        self.nx_round = nx_round
        self.seed = seed
        self.step_times = []
        self.problem_class = lambda env: R1Problem(
            env, variant=variant, delta_x=delta_x, alpha_out=alpha_out, nx_round=nx_round, seed=seed
        )

    def action(self, env):
        t0 = time.perf_counter()
        a = super().action(env)
        dt = time.perf_counter() - t0
        # Record planning event time when a new plan was computed
        if dt > 0.005:
            self.step_times.append(dt)
        return a


def run_single(task):
    """Run one (setting_dict, variant, budget, delta_x, alpha_out) episode."""
    s = task["setting"]
    variant = task["variant"]
    budget = task["budget"]
    delta_x = task.get("delta_x", 40.0)
    alpha_out = task.get("alpha_out", 0.4)

    env = core.factory(s)
    rng = np.random.default_rng(s["seed"])

    if variant == "cost_aware_batch":
        pol = None
    else:
        pol = R1Policy(
            variant=variant,
            budget=budget,
            delta_x=delta_x,
            alpha_out=alpha_out,
            seed=s["seed"],
        )

    score = 0.0
    info = {}
    while not env.done:
        if pol is None:
            a = choose(env, "cost_aware_batch", rng)
        else:
            a = pol.action(env)
        _, reward, _, info = env.step(a)
        score += float(reward.sum())

    fuel_l = float(env.fuel_liters)
    saved_l = float(env.saved_liters)
    comp = float(info["completed"] / env.n)
    late = float(env.late)
    cost = float(info["cost"])
    obj = float(score)

    times = pol.step_times if pol is not None else []
    return {
        "exp": task["exp"],
        "suite": s["suite"],
        "fleet": s["fleet"],
        "family": s["family"],
        "setting": s["setting"],
        "seed": s["seed"],
        "variant": variant,
        "budget": budget,
        "delta_x": delta_x,
        "alpha_out": alpha_out,
        "objective": obj,
        "cost": cost,
        "fuel_l": fuel_l,
        "saved_l": saved_l,
        "completion": comp,
        "late_min": late,
        "n_events": len(times),
        "time_median": float(np.median(times)) if times else 0.0,
        "time_p95": float(np.percentile(times, 95)) if times else 0.0,
        "time_max": float(np.max(times)) if times else 0.0,
        "times": times,
    }


def main():
    all_settings = core.settings()
    by_key = {(s["fleet"], s["family"], s["setting"]): s for s in all_settings}

    tasks = []

    # 1. Exp A & B: Ablation (RGCS, RGCS-OT, RGCS-Relaxed) + Optimization Baselines (Init-Only, LS-Rand, cost_aware_batch)
    ab_settings = [
        by_key[(20, "operational", "main")],
        by_key[(20, "operational", "wait_low")],
        by_key[(20, "operational", "wait_medium")],
        by_key[(50, "operational", "fleet_50")],
        by_key[(100, "operational", "fleet_100")],
    ]
    for s_base in ab_settings:
        n_seeds = 10 if s_base["fleet"] <= 50 else 5
        for i in range(n_seeds):
            s = dict(s_base, seed=s_base["seed_base"] + i)
            for v in ["cost_aware_batch", "init_only", "ls_rand", "rgcs_ot", "rgcs_relaxed", "rgcs"]:
                tasks.append({"exp": "ablation_baselines", "setting": s, "variant": v, "budget": 512})

    # 2. Exp C: Budget-Timing-Quality tradeoff B_tau in {64, 128, 256, 512} across N in {20, 50, 100, 200}
    scale_keys = [
        (20, "operational", "main"),
        (50, "operational", "fleet_50"),
        (100, "operational", "fleet_100"),
        (200, "operational", "fleet_200"),
    ]
    for sk in scale_keys:
        s_base = by_key[sk]
        fl = sk[0]
        n_seeds = 5 if fl <= 100 else 3
        for i in range(n_seeds):
            s = dict(s_base, seed=s_base["seed_base"] + i)
            tasks.append({"exp": "budget_tradeoff", "setting": s, "variant": "cost_aware_batch", "budget": 0})
            for b in [64, 128, 256, 512]:
                tasks.append({"exp": "budget_tradeoff", "setting": s, "variant": "rgcs", "budget": b})

    # 3. Exp D: Sensitivity (delta_x in {20, 40, 80}, alpha_out in {0.0, 0.2, 0.4, 0.8}) on N=20 main & wait_low (10 seeds)
    for s_base in [by_key[(20, "operational", "main")], by_key[(20, "operational", "wait_low")]]:
        for i in range(10):
            s = dict(s_base, seed=s_base["seed_base"] + i)
            for dx in [20.0, 40.0, 80.0]:
                tasks.append({"exp": "sens_dx", "setting": s, "variant": "rgcs", "budget": 512, "delta_x": dx})
            for ao in [0.0, 0.2, 0.4, 0.8]:
                tasks.append({"exp": "sens_alpha", "setting": s, "variant": "rgcs", "budget": 512, "alpha_out": ao})

    print(f"Total tasks scheduled: {len(tasks)}", flush=True)
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_single, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx % 40 == 0 or idx == len(tasks):
                print(f"Completed {idx}/{len(tasks)} in {time.perf_counter()-t0:.1f}s", flush=True)

    # Save raw JSON and CSV (excluding list column for CSV)
    (OUT_DIR / "r1_results_raw.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "times"} for r in results])
    df.to_csv(OUT_DIR / "r1_results_summary.csv", index=False)
    print(f"Saved results to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
