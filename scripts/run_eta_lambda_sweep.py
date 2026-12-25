"""R3-10: Platoon drag-reduction scaling sensitivity eta_lambda(g) = lambda * eta(g)
for lambda in {0.5, 1.0, 1.5} on 10 matched N=20 nominal and 10 matched N=100 wait_low instances.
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

import run_planning_cap3 as core
from learning_development_rules import choose
from relational_planning_v51 import Policy as BasePolicy
from run_fast_rgcs_benchmark import FastStageProblem


def run_one(task):
    s, lam = task
    import physical_arc_simulator as pas
    import physical_fuel as pf
    res = {"fleet": s["fleet"], "setting": s["setting"], "seed": s["seed"], "lam": lam}
    for m in ["batch", "rgcs"]:
        env = core.factory(s)
        # Scale platoon saving factor via drag_multiplier equivalent on aerodynamic saving?
        # Here we scale env.drag_multiplier by lam so saved aerodynamic drag scales strictly as lambda * eta(g)
        orig_drag = getattr(env, "drag_multiplier", 1.0)
        env.drag_multiplier = orig_drag * lam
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
    for (fl, st), g0 in df.groupby(["fleet", "setting"]):
        print(f"\n=== N={fl} ({st}, n=10) ===")
        for lam, g in g0.groupby("lam"):
            dj = (g["J_rgcs"] - g["J_batch"]).mean()
            rf = (g["F_batch"].sum() - g["F_rgcs"].sum()) / g["F_batch"].sum() * 100.0
            rp = g["S_rgcs"].sum() / (g["F_rgcs"].sum() + g["S_rgcs"].sum()) * 100.0
            print(f"  lambda={lam:.1f}: RGCS={g['J_rgcs'].mean():.2f}, Batch={g['J_batch'].mean():.2f}, dJ={dj:+.3f}, R_F={rf:.3f}%, R_P={rp:.3f}%")


if __name__ == "__main__":
    main()
