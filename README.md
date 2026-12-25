# RGCS Reproducibility Package (Knowledge-Based Systems)

This repository provides the **source code**, **generated experimental instances**, and **numerical experimental results** for the RGCS manuscript submitted to *Knowledge-Based Systems* (KBS).

## 1. Environment

Experiments were conducted in a single-threaded serial Python environment (`Python 3.14`). Recommended setup:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Directory Structure

```text
RGCS_KBS_Reproducibility/
├── src/          # Core RGCS / incremental online algorithm source code
├── scripts/      # Experiment and benchmark scripts
├── data/         # Network data (Arc.csv) and main experiment configuration (experiment_config.json)
├── results/      # Final numerical experimental results (CSV/JSON)
├── requirements.txt
├── LICENSE
└── README.md
```

## 3. Main Experiment Configuration

See `data/experiment_config.json` for the exact parameters used in the manuscript:
- Event evaluation budget: `B_tau = 512` (`B_pre = 256`, `B_single = 128`)
- Decision interval: `Delta_t = 600 s`
- Maximum platoon size: `L_max = 3`
- Fleet sizes: `N in {20, 50, 100, 200}`

## 4. Script-to-Result Mapping

| Manuscript / Response Report | Script | Output file(s) in `results/` |
|---|---|---|
| Table 2 Panel A (780-instance ablation) | `scripts/run_ccg_780.py`, `scripts/run_rgcs_ot_780.py` | `ccg_780.csv`, `ccg_780_summary.json`, `rgcs_ot_780.csv`, `rgcs_ot_780_summary.json` |
| Table 2 Panel B (RGCS/CCG/CCG-OT/RGCS-OT stress-test ablation) | `scripts/run_relaxed_panelB.py` | `stress_probe_results.csv` |
| Panel B SA/TS initialization comparison (Table 3) | `scripts/run_panelB_sa_ts_init.py` | `panelB_sa_ts_init.csv` |
| Table 3 (SA/TS baselines) | `scripts/run_sa_ts_baselines.py`, `scripts/run_sa_ts_init.py` | `sa_ts_results.csv`, `sa_ts_init_results.csv` |
| Figure 3 (overall platooning share) | `scripts/compute_platooning_share.py` | `platooning_share_summary.json` |
| Table 8 (runtime & budget trade-off) | `scripts/run_table9_10_unified.py` | `table9_10_unified.json` |
| Tables A3–A4 (drag-factor & sensitivity) | `scripts/run_eta_lambda_exact.py`, `scripts/run_cmax_dt_sensitivity.py`, `scripts/run_multiscale_sensitivity.py` | `eta_lambda_exact_results.csv` |
| Small-scale exact/reference check | `scripts/run_small_exact_ref.py` | `small_scale_ref_summary.json` |
| Exploratory fast benchmark | `scripts/run_fast_rgcs_benchmark.py` | `fast_rgcs_benchmark.json` *(exploratory; not Table 8)* |
| R1 summary table | `scripts/summarize_r1_results.py` | `r1_results_summary.csv` |

## 5. License

Code is released under the **MIT License** (see `LICENSE`).
