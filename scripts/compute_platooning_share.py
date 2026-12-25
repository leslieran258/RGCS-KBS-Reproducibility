"""Compute:
1. Overall platooning share (platooned moving vehicle-steps / total moving vehicle-steps) for N=20,50,100,200.
2. Small-scale N=10 optimality gap check (RGCS vs exhaustive single-event/exhaustive-profile reference).
"""
import json
import sys
import types
from pathlib import Path
import numpy as np

if "openpyxl" not in sys.modules:
    _ox = types.ModuleType("openpyxl")
    _ox.Workbook = object
    _ox.load_workbook = None
    sys.modules["openpyxl"] = _ox

GNN_DIR = Path(__file__).resolve().parent.parent / "src"
OUT_DIR = Path(__file__).resolve().parent.parent / "results"
sys.path.insert(0, str(GNN_DIR))

import run_planning_cap3 as core
from planning_cap3_selected import Policy

all_settings = core.settings()
by_key = {(s["fleet"], s["family"], s["setting"]): s for s in all_settings}

print("=== OVERALL PLATOONING SHARE (MOVING VEHICLE-STEPS) ===")
share_summary = {}
for fl, name in [(20, "main"), (50, "fleet_50"), (100, "fleet_100"), (200, "fleet_200")]:
    s_base = by_key[(fl, "operational", name)]
    n_seeds = 5 if fl <= 100 else 2
    tot_moving = 0
    plat_moving = 0
    for i in range(n_seeds):
        s = dict(s_base, seed=s_base["seed_base"] + i)
        env = core.factory(s)
        pol = Policy(budget=512)
        while not env.done:
            a = pol.action(env)
            # Count moving trucks (action > 0 and not completed)
            moving_now = sum(1 for k in range(env.n) if (not env.completed[k]) and a[k] > 0)
            tot_moving += moving_now
            env.step(a)
        plat_moving += sum(int(v) for k, v in env.size_counts.items() if int(k) >= 2)
    pct = plat_moving / max(1, tot_moving) * 100.0
    share_summary[fl] = {"platooned_steps": plat_moving, "total_moving_steps": tot_moving, "share_pct": round(pct, 2)}
    print(f"N={fl:3d} ({n_seeds} seeds): platooned={plat_moving}, total_moving={tot_moving}, share={pct:.2f}%")

(OUT_DIR / "platooning_share_summary.json").write_text(json.dumps(share_summary, indent=2), encoding="utf-8")
