"""Exact R3-10 platoon drag-reduction scaling sensitivity: eta_lambda(g) = lambda * eta(g).
Scales ONLY eta in PhysicalArcSimulator.travel_cost (solo drag, rolling, and engine fuel untouched).
Runs lambda in {0.5, 1.0, 1.5} on 10 matched N=20 nominal and 10 matched N=100 wait_low instances.
"""
import sys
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

import physical_arc_simulator as pas
from physical_fuel import fuel_components
import run_planning_cap3 as core
from learning_development_rules import choose
from relational_planning_v51 import Policy as BasePolicy
from run_fast_rgcs_benchmark import FastStageProblem


def _scaled_travel_cost(self, distance_km, speed_kmh, mass_kg, eta):
    parts = fuel_components(
        distance_km,
        speed_kmh,
        mass_kg,
        getattr(self, "drag_multiplier", 1.0),
        getattr(self, "rolling_multiplier", 1.0),
    )
    lam = getattr(self, "eta_lambda", 1.0)
    saving = parts["drag_l"] * (eta * lam)
    litres = parts["engine_l"] + parts["drag_l"] + parts["rolling_l"] - saving
    self.engine_liters += parts["engine_l"]
    self.drag_liters += parts["drag_l"] - saving
    self.rolling_liters += parts["rolling_l"]
    self.fuel_liters += litres
    self.saved_liters += saving
    return self.fuel_cost_per_l * litres, self.fuel_cost_per_l * saving


pas.PhysicalArcSimulator.travel_cost = _scaled_travel_cost


def run_one(task):
    s, lam = task
    pas.PhysicalArcSimulator.travel_cost = _scaled_travel_cost
    res = {"fleet": s["fleet"], "setting": s["setting"], "seed": s["seed"], "lam": lam}
    for m in ["batch", "rgcs"]:
        env = core.factory(s)
        env.eta_lambda = lam
        if m == "batch":
            rng = np.random.default_rng(s["seed"])
            sc = 0.0
            while not env.done:
                _, r, _, _ = env.step(choose(env, "cost_aware_batch", rng))
                sc += float(r.sum())
        else:
            pol = BasePolicy("relation_rollout", 512)
            pol.problem_class = lambda e: FastStageProblem(e, "stage")
            sc = 0.0
            while not env.done:
                _, r, _, _ = env.step(pol.action(env))
                sc += float(r.sum())
        res[f"J_{m}"] = float(sc)
        res[f"F_{m}"] = float(env.fuel_liters)
        res[f"S_{m}"] = float(env.saved_liters)
    return res


def main():
    by_key = {(s["fleet"], s["family"], s["setting"]): s for s in core.settings()}
    s20 = by_key[(20, "operational", "main")]
    s100_wl = dict(by_key[(20, "operational", "wait_low")], fleet=100, setting="wait_low")
    tasks = []
    for base, off in [(s20, 0), (s100_wl, 10000)]:
        for i in range(10):
            s = dict(base, seed=base["seed_base"] + off + i)
            for lam in [0.5, 1.0, 1.5]:
                tasks.append((s, lam))
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(run_one, t) for t in tasks]):
            rows.append(fut.result())
    df = pd.DataFrame(rows)
    out_csv = r"scripts/\eta_lambda_exact_results.csv"
    df.to_csv(out_csv, index=False)
    for (fl, st), g0 in df.groupby(["fleet", "setting"]):
        print(f"\n=== N={fl} ({st}, n=10) ===")
        for lam, g in g0.groupby("lam"):
            dj = (g["J_rgcs"] - g["J_batch"]).mean()
            rf = (g["F_batch"].sum() - g["F_rgcs"].sum()) / g["F_batch"].sum() * 100.0
            rp = g["S_rgcs"].sum() / (g["F_rgcs"].sum() + g["S_rgcs"].sum()) * 100.0
            w = int((g["J_rgcs"] > g["J_batch"] + 1e-9).sum())
            t = int((np.abs(g["J_rgcs"] - g["J_batch"]) <= 1e-9).sum())
            l = int((g["J_rgcs"] < g["J_batch"] - 1e-9).sum())
            print(f"  lambda={lam:.1f}: RGCS={g['J_rgcs'].mean():.2f}, Batch={g['J_batch'].mean():.2f}, dJ={dj:+.3f} ({w}/{t}/{l}), R_F={rf:.3f}%, R_P={rp:.3f}%")


if __name__ == "__main__":
    main()
