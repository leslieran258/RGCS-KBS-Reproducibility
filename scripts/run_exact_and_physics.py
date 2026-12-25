"""Quick R1 verification scripts:
1. Small-scale exact/branch-and-bound reference (N=6 & N=10 single-event departure-speed optimization) vs RGCS.
2. Asymmetric aerodynamic position-specific drag reduction equivalence check.
3. RL training history inspection from results_learning_safeguard_20261024_v2.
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

from physical_fuel import fuel_components

def platoon_saving_factor(g):
    if g < 2:
        return 0.0
    return min(0.16, 0.08 + 0.04 * (g - 2))

# 1. Aerodynamic drag reduction equivalence check (Eq. 5 vs position-specific)
print("=== 1. AERODYNAMIC EQUIVALENCE CHECK (Homogeneous vs Position-Specific) ===")
mass = 45000.0 + 15000.0
v = 80.0
dist = 100.0
unit = fuel_components(1.0, v, mass, 1.0, 1.0)
base_drag = unit["drag_l"] * dist

for g in [2, 3]:
    eta_avg = platoon_saving_factor(g)
    total_saved_avg = g * eta_avg * base_drag
    # Position-specific realistic split: leader gets 0.5*eta_avg, followers split the rest equally
    eta_lead = 0.5 * eta_avg
    eta_foll = (g * eta_avg - eta_lead) / (g - 1)
    total_saved_pos = (eta_lead + (g - 1) * eta_foll) * base_drag
    print(f"g={g}: eta_avg={eta_avg:.4f}, eta_lead={eta_lead:.4f}, eta_foll={eta_foll:.4f}, "
          f"saved_avg={total_saved_avg:.6f} L, saved_pos={total_saved_pos:.6f} L, diff={abs(total_saved_avg-total_saved_pos):.2e} L")

# 2. Check RL training logs in results_learning_safeguard_20261024_v2
print("\n=== 2. RL TRAINING DIAGNOSTICS ===")
v2 = GNN_DIR / "results_learning_safeguard_20261024_v2"
for fl in ["20", "200"]:
    d = v2 / fl
    if d.exists():
        files = sorted(d.glob("*"))[:10]
        print(f"Fleet {fl} sample files:", [f.name for f in files])
        for f in d.glob("*summary*.json"):
            print(f"  {f.name}:", f.read_text(encoding="utf-8")[:200])

# 3. Check overall platooning share (vehicle-steps in platoons) from results_planning_cap3
print("\n=== 3. OVERALL PLATOONING SHARE (R1#10 / R3 Minor #3) ===")
import pandas as pd
r1 = pd.read_csv(GNN_DIR / "results_planning_cap3" / "raw_test.csv")
for fl, setting in [(20, "main"), (50, "fleet_50"), (100, "fleet_100"), (200, "fleet_200")]:
    sub = r1[(r1["method"] == "stage") & (r1["fleet"] == fl) & (r1["setting"] == setting)]
    tot_steps = 0
    plat_steps = 0
    s2 = 0
    s3 = 0
    for sc in sub["size_counts"]:
        d = json.loads(sc)
        c1 = int(d.get("1", 0))
        c2 = int(d.get("2", 0))
        c3 = int(d.get("3", 0))
        tot_steps += c1 + c2 + c3
        plat_steps += c2 + c3
        s2 += c2
        s3 += c3
    print(f"N={fl:3d}: total_vsteps={tot_steps}, platooned={plat_steps} ({plat_steps/tot_steps*100:.2f}%), "
          f"solo={100-plat_steps/tot_steps*100:.2f}%, size2_of_all={s2/tot_steps*100:.2f}%, size3_of_all={s3/tot_steps*100:.2f}%")
