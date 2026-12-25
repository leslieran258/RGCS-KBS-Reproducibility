import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
df = pd.read_csv(OUT_DIR / "r1_results_summary.csv")
raw = json.loads((OUT_DIR / "r1_results_raw.json").read_text(encoding="utf-8"))

rng = np.random.default_rng(2026)
def boot_ci(arr, n_boot=5000):
    arr = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

print("=== 1. ABLATION & OPTIMIZATION BASELINES (vs cost_aware_batch & vs RGCS) ===")
ab = df[df["exp"] == "ablation_baselines"]
keys = ["fleet", "setting", "seed"]
piv = ab.pivot(index=keys, columns="variant", values="objective")
for v in ["init_only", "ls_rand", "rgcs_ot", "rgcs_relaxed", "rgcs"]:
    diff_b = piv[v] - piv["cost_aware_batch"]
    lo, hi = boot_ci(diff_b)
    diff_r = piv["rgcs"] - piv[v]
    w = (diff_r > 1e-6).sum()
    t = (diff_r.abs() <= 1e-6).sum()
    l = (diff_r < -1e-6).sum()
    print(f"{v:14s}: dJ_vs_batch={diff_b.mean():6.3f} [{lo:6.3f}, {hi:6.3f}] | RGCS_vs_{v}: W/T/L={w}/{t}/{l}, mean={diff_r.mean():+.4f}")

print("\n--- Breakdown by setting (dJ vs cost_aware_batch) ---")
for (fl, st), g in piv.groupby(level=["fleet", "setting"]):
    vals = {v: (g[v] - g["cost_aware_batch"]).mean() for v in ["init_only", "ls_rand", "rgcs_ot", "rgcs_relaxed", "rgcs"]}
    print(f"N={fl:3d} {st:12s} (n={len(g):2d}): " + ", ".join(f"{k}={v:.2f}" for k, v in vals.items()))

print("\n=== 2. BUDGET-TIMING-QUALITY TRADEOFF (B_tau in 64, 128, 256, 512) ===")
bt = [r for r in raw if r["exp"] == "budget_tradeoff"]
bt_df = pd.DataFrame([{k: v for k, v in r.items() if k != "times"} for r in bt])
base_bt = bt_df[bt_df["variant"] == "cost_aware_batch"].set_index(["fleet", "seed"])
for fl in [20, 50, 100, 200]:
    print(f"Fleet N={fl}:")
    for b in [64, 128, 256, 512]:
        sub = [r for r in bt if r["fleet"] == fl and r["variant"] == "rgcs" and r["budget"] == b]
        djs = [r["objective"] - base_bt.loc[(fl, r["seed"]), "objective"] for r in sub]
        rfs = [(base_bt.loc[(fl, r["seed"]), "fuel_l"] - r["fuel_l"]) / base_bt.loc[(fl, r["seed"]), "fuel_l"] * 100 for r in sub]
        all_t = [t for r in sub for t in r["times"]]
        med = float(np.median(all_t)) if all_t else 0.0
        p95 = float(np.percentile(all_t, 95)) if all_t else 0.0
        mx = float(np.max(all_t)) if all_t else 0.0
        print(f"  B={b:3d}: dJ={np.mean(djs):6.3f}, RF={np.mean(rfs):6.3f}%, med={med:6.3f}s, P95={p95:6.3f}s, max={mx:6.3f}s (events={len(all_t)})")

print("\n=== 3. SENSITIVITY: delta_x (km) ===")
sdx = df[df["exp"] == "sens_dx"]
for st in ["main", "wait_low"]:
    sub = sdx[sdx["setting"] == st]
    for dx in [20.0, 40.0, 80.0]:
        g = sub[sub["delta_x"] == dx]
        print(f"  {st:8s} dx={dx:4.0f}km: J={g['objective'].mean():8.2f}, fuel={g['fuel_l'].mean():8.1f}L, med_t={g['time_median'].mean():.3f}s")

print("\n=== 4. SENSITIVITY: alpha_out ===")
sao = df[df["exp"] == "sens_alpha"]
for st in ["main", "wait_low"]:
    sub = sao[sao["setting"] == st]
    for ao in [0.0, 0.2, 0.4, 0.8]:
        g = sub[sub["alpha_out"] == ao]
        print(f"  {st:8s} alpha_out={ao:.1f}: J={g['objective'].mean():8.2f}, fuel={g['fuel_l'].mean():8.1f}L, med_t={g['time_median'].mean():.3f}s")
