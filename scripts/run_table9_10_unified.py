"""Unified benchmark for Table 9 and Table 10 on the EXACT SAME 5 nominal instances
per fleet size (N=20, 50, 100, 200) using lossless hash-indexed FastPolicy.
Guarantees Table 10 Max (B=512) >= Table 9 Median (B=512).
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_planning_cap3 as core
from learning_development_rules import choose
from run_fast_rgcs_benchmark import FastPolicy

all_settings = core.settings()
by_key = {(s["fleet"], s["family"], s["setting"]): s for s in all_settings}
scale_keys = [
    (20, "operational", "main"),
    (50, "operational", "fleet_50"),
    (100, "operational", "fleet_100"),
    (200, "operational", "fleet_200"),
]

N_SEEDS = 5
out = {}
for fl, fam, st in scale_keys:
    s_base = by_key[(fl, fam, st)]
    # Batch baseline on the exact 5 seeds
    batch_j, batch_f = [], []
    for i in range(N_SEEDS):
        s = dict(s_base, seed=s_base["seed_base"] + i)
        env = core.factory(s)
        rng = np.random.default_rng(s["seed"])
        sc = 0.0
        while not env.done:
            a = choose(env, "cost_aware_batch", rng)
            _, r, _, _ = env.step(a)
            sc += float(r.sum())
        batch_j.append(sc)
        batch_f.append(float(env.fuel_liters))

    row = {"n": N_SEEDS, "budgets": {}}
    t512 = []
    for b in [64, 128, 256, 512]:
        djs, rfs, max_ts = [], [], []
        for i in range(N_SEEDS):
            s = dict(s_base, seed=s_base["seed_base"] + i)
            env = core.factory(s)
            pol = FastPolicy(budget=b, fast=True)
            sc = 0.0
            while not env.done:
                a = pol.action(env)
                _, r, _, _ = env.step(a)
                sc += float(r.sum())
            djs.append(sc - batch_j[i])
            rfs.append((batch_f[i] - float(env.fuel_liters)) / batch_f[i] * 100.0)
            mt = max(pol.step_times) if pol.step_times else 0.0
            max_ts.append(mt)
            if b == 512:
                t512.append(mt)
        row["budgets"][b] = {
            "mean_dJ": round(float(np.mean(djs)), 3),
            "mean_RF": round(float(np.mean(rfs)), 3),
            "max_s": round(float(np.max(max_ts)), 2),
        }
    q1, med, q3 = np.percentile(t512, [25, 50, 75])
    row["t512_med"] = round(float(med), 2)
    row["t512_q1"] = round(float(q1), 2)
    row["t512_q3"] = round(float(q3), 2)
    out[fl] = row
    bs = row["budgets"]
    print(
        f"N={fl:3d}: T9 Med[Q1,Q3]={med:.2f} [{q1:.2f},{q3:.2f}] | "
        f"T10 dJ={bs[512]['mean_dJ']:.3f} RF={bs[512]['mean_RF']:.3f}% | "
        f"Max={bs[64]['max_s']:.2f}/{bs[128]['max_s']:.2f}/{bs[256]['max_s']:.2f}/{bs[512]['max_s']:.2f}",
        flush=True,
    )

Path(r"scripts/\table9_10_unified.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
