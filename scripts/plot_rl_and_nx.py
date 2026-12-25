import json
import sys
import types
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if "openpyxl" not in sys.modules:
    _ox = types.ModuleType("openpyxl")
    _ox.Workbook = object
    _ox.load_workbook = None
    sys.modules["openpyxl"] = _ox

GNN_DIR = Path(__file__).resolve().parent.parent / "src"
PIC_DIR = Path(__file__).resolve().parent.parent / "results"
sys.path.insert(0, str(GNN_DIR))

# 1. Plot RL validation curves across N=20, 50, 100, 200
v2 = GNN_DIR / "results_learning_safeguard_20261024_v2"
fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2), sharex=True)
algos = [("idqn", "IDQN", "#1f77b4"), ("vdn", "VDN", "#d62728"), ("qmix", "QMIX", "#2ca02c"), ("mappo", "MAPPO", "#ff7f0e")]
rgcs_vals = {20: 3136, 50: 7855, 100: 15717, 200: 31405}

for ax, fl in zip(axes.flat, [20, 50, 100, 200]):
    for algo, label, col in algos:
        curves = []
        eps = None
        for sd in range(5):
            p = v2 / str(fl) / algo / f"seed{sd}" / "validation_curve.csv"
            if p.exists():
                df = pd.read_csv(p)
                if eps is None:
                    eps = df["episode"].values if "episode" in df.columns else np.arange(1, len(df) + 1) * 100
                ycol = "objective" if "objective" in df.columns else ("mean_objective" if "mean_objective" in df.columns else df.columns[1])
                curves.append(df[ycol].values)
        if curves:
            arr = np.vstack(curves)
            mean = arr.mean(axis=0)
            sd_v = arr.std(axis=0)
            ax.plot(eps, mean, marker="o", markersize=3.5, label=label, color=col, linewidth=1.6)
            ax.fill_between(eps, mean - sd_v, mean + sd_v, color=col, alpha=0.14)
    ax.axhline(rgcs_vals[fl], color="black", linestyle="--", linewidth=1.2, label="RGCS (test ref.)")
    ax.set_title(f"$N={fl}$ trucks", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    if fl in [20, 100]:
        ax.set_ylabel("Validation objective $J$", fontsize=9)
    if fl in [100, 200]:
        ax.set_xlabel("Training episode", fontsize=9)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=[0, 0.06, 1, 1])
out_pdf = PIC_DIR / "rl_validation_curves.pdf"
fig.savefig(out_pdf, bbox_inches="tight")
plt.close(fig)
print(f"Saved {out_pdf}")

# 2. Position-rounding precision n_x in {3, 4, 5} sensitivity on N=20 main (5 seeds)
import run_planning_cap3 as core
from planning_cap3_selected import Policy

all_settings = core.settings()
by_key = {(s["fleet"], s["family"], s["setting"]): s for s in all_settings}
s_main = by_key[(20, "operational", "main")]

print("\n=== POSITION-ROUNDING PRECISION n_x SENSITIVITY (N=20 main, 5 seeds) ===")
# Check realized trajectories under n_x = 3, 4, 5 (corresponding to 1 m, 0.1 m, 0.01 m)
counts = {3: 0, 4: 0, 5: 0}
tot_moving = 0
for i in range(5):
    s = dict(s_main, seed=s_main["seed_base"] + i)
    env = core.factory(s)
    pol = Policy(budget=512)
    while not env.done:
        a = pol.action(env)
        # Before step, check moving trucks' (arc, speed, round(offset, nx))
        moving = [k for k in range(env.n) if (not env.completed[k]) and a[k] > 0]
        tot_moving += len(moving)
        for nx in [3, 4, 5]:
            buckets = {}
            for k in moving:
                arc = env.requests[k]["route_arcs"][env.index[k]]
                key = (arc, int(a[k]), round(float(env.offset[k]), nx))
                buckets[key] = buckets.get(key, 0) + 1
            counts[nx] += sum(c for c in buckets.values() if c >= 2)
        env.step(a)

for nx in [3, 4, 5]:
    print(f"n_x={nx} (tol ~{10**(3-nx):.2f} m): platooned_vsteps={counts[nx]}/{tot_moving} ({counts[nx]/tot_moving*100:.2f}%)")
