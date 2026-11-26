## Active Learning

Trained checkpoints are on [Google Drive](https://drive.google.com/drive/folders/1OtSqc7P6fwnBDbbSA7g8mPSRJAh9eb64?usp=sharing). Place them under `stochastic_volatility_hd/models` before regenerating tables or figures from existing runs.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) with Python 3.12 (`.python-version`, `pyproject.toml`, `uv.lock`). From the repository root:

```bash
uv sync
```

On Windows and Linux the lockfile installs PyTorch with CUDA 12.6 from `https://download.pytorch.org/whl/cu126`. On macOS it installs the PyPI build of PyTorch.

`uv run` executes a command in that environment. Model scripts expect their own folder as the working directory:

```bash
cd stochastic_volatility_hd
uv run python main.py
```

The full paper pipeline, from the repository root:

```bash
uv run bash run.sh
```

```powershell
uv run powershell -File .\run.ps1
```

`run.sh` / `run.ps1` call Internet Appendix IA.A (free-boundary model), Section 4 with Appendices B and C (stochastic-volatility economies), and Internet Appendix IA.C (tree model). The stochastic-volatility and tree runs are long and expect a GPU.

## stochastic_volatility_hd

Section 4, Quantitative analysis, of `manuscript.pdf`, together with Appendix B (numerical implementation) and Appendix C (additional numerical results). Outputs are written under `stochastic_volatility_hd/models`. A script that finds `model_best.pt` loads that checkpoint and does not retrain it.

`agents2` trains all eight method configurations (basic, residual-adaptive refinement, loss balancing, and time-stepping, in each combination). `agents20` and `agents40` train the four core methods: basic, basic with residual-adaptive refinement, time-stepping, and time-stepping with residual-adaptive refinement. Calibrated cases train time-stepping with residual-adaptive refinement only.

`run.sh` and `run.ps1` in this folder run the paper pipeline, in order:

| Script | Manuscript | What it does |
| --- | --- | --- |
| `numerical.py` | Section 4.3, Appendix C Figure 3 | 2-agent finite-difference benchmark. `main.py` reads `models/numerical/numerical_6.0_1.15_0.06_0.1.npz`. |
| `main.py` | Sections 4.2–4.4, Tables 2–4 | Train or load `agents2`, `agents20`, and `agents40`, write comparison plots and tables, and simulate the time-stepping residual-adaptive checkpoint. |
| `main_calibrated.py` | Section 4.4 | Calibrated grid over retirement rate and mean idiosyncratic volatility, the nine \((\tau, \bar{v})\) cells in the wealth-inequality comparison. Writes `models/agents20_calibrated_parameter_outcomes.tex`. The 40-agent call is commented out in `__main__`. |
| `gini_significance.py` | Section 4.4 | Paired-path test of the `agents20` Gini contrast. Needs those checkpoints. |
| `gini_zero_v_volatility.py` | Section 4.4 | `agents20` Gini with stochastic volatility of \(v\) against a zero-volatility-of-\(v\) counterfactual on the same trained network. |
| `diagnostics.py` | Appendix B, Table 6 | Parameter count, memory, time, and FLOPs for fresh 2-, 20-, and 40-agent networks. Does not need checkpoints. Writes `models/diagnostics/compute_memory.csv` and `.tex`. |

Other entry points, run the same way with `uv run python <script>` from this folder:

| Script | Manuscript | What it does |
| --- | --- | --- |
| `main_agents2_long_basic.py` | Appendix C, Table 7 | Train a basic 2-agent model for as many epochs as the full time-stepping march. Writes `models/agents2/basic_long` and `models/agents2/comparison_basic_long`. |
| `main_agents40_capacity.py` | Appendix C, Table 8 | L-BFGS, deeper, and wider variants of the `agents40` time-stepping residual-adaptive run. Writes `models/agents40_capacity`. |
| `main_gamma_explore_40.py` | Section 4.1 | 40-agent search over risk aversion, discount rate, and depreciation behind the calibration in Table 1. |
| `generate_gini_parameter_table.py` | Section 4.4 | LaTeX comparative-statics table from one simulation of each existing calibrated checkpoint. Same default grid as `main_calibrated.py`; it does not train. |
| `regenerate_slice_plots_all.py` | Appendix C, Figure 3 | Redraw the 2-agent slice figures from existing checkpoints. Does not train. |
| `simulate.py` | Section 4.2, Appendix B | Forward simulation of the three baseline cases: 100 paths, 500 years, step 0.08, 20% burn-in. `main.py` calls the same routine. |
