"""Extended RL training at large scale (N=50 and N=200, 1000 episodes = 2x baseline)
for QMIX and MAPPO (seed 0 each), evaluated on the 20 frozen nominal test instances.
"""
import json
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

if "openpyxl" not in sys.modules:
    _ox = types.ModuleType("openpyxl")
    _ox.Workbook = object
    _ox.load_workbook = None
    sys.modules["openpyxl"] = _ox

GNN_DIR = Path(__file__).resolve().parent.parent / "src"
OUT_DIR = Path(r"scripts/\rl_extended_large")
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(GNN_DIR))


def run_one(args):
    kind, fleet, seed, episodes = args
    import run_learning_benchmark_20261015 as engine
    from latest_departure_safeguard_20261024 import factory
    engine.FACTORY = factory({})
    out = OUT_DIR / f"{kind}_N{fleet}_ep{episodes}_seed{seed}"
    t0 = time.perf_counter()
    model, _ = engine.train(kind, fleet, seed, out, episodes=episodes, validation=True)
    test_seeds = [560000000 + fleet * 10000 + i for i in range(20)]
    model.eval()
    rows = [engine.episode(model, kind, fleet, ts)[0] for ts in test_seeds]
    res = {
        "kind": kind,
        "fleet": fleet,
        "seed": seed,
        "episodes": episodes,
        "train_sec": round(time.perf_counter() - t0, 1),
        "mean_J": round(float(np.mean([r["objective"] for r in rows])), 2),
        "completion_pct": round(float(np.mean([r["completion"] for r in rows]) * 100.0), 2),
        "mean_late": round(float(np.mean([r["late"] for r in rows])), 2),
        "mean_fuel_l": round(float(np.mean([r["fuel_liters"] for r in rows])), 1),
    }
    print(f"DONE {kind} N={fleet} ep={episodes} seed={seed}: J={res['mean_J']}, comp={res['completion_pct']}%, fuel={res['mean_fuel_l']}L ({res['train_sec']}s)", flush=True)
    return res


def main():
    jobs = [
        ("qmix", 50, 0, 1000),
        ("mappo", 50, 0, 1000),
        ("qmix", 200, 0, 1000),
        ("mappo", 200, 0, 1000),
    ]
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(run_one, j) for j in jobs]):
            results.append(fut.result())
    (OUT_DIR / "rl_extended_large_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
