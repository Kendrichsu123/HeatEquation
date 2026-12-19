# 1D Heat Equation — PINN vs. Finite Differences

A physics-informed neural network (PINN) solving the 1D heat equation, benchmarked against an explicit
finite-difference scheme across a sweep of grid spacings (Δx, Δt) and thermal diffusivities (D). High school
research (2023–25) with the NSF-Simons Center at UC Irvine, written up as a first-authored comparison of the two
methods.

## Problem

u_t = D·u_xx on x, t ∈ [0, 1], with u(x, 0) = sin(πx) and u(0, t) = u(1, t) = 0.
Exact solution: u(x, t) = sin(πx)·e^(−π²Dt), used only to measure error.

## Method

- **PINN** (`heat_pinn.py`, `RunSeeds.py`): a fully connected network (5 layers, width 80, tanh) takes (x, t).
  Its output is transformed as u = sin(πx) + t·x(1−x)·NN(x, t), so the initial and boundary conditions hold
  exactly and the loss is only the mean squared PDE residual (u_t − D·u_xx)², with derivatives from automatic
  differentiation. Collocation points are the (Δx, Δt) grid; Adam, 2500 full-batch epochs (float64 in
  `RunSeeds.py`).
- **Finite differences** (`ExplicitFDM_fig_2_1.m`): forward-time, centred-space explicit scheme, stable only when
  D·Δt/Δx² ≤ 1/2.
- **Metrics** (against the exact solution): MSE on a 300 × 300 evaluation grid; MSE and maximum absolute error at
  300 points on the diagonal x = t; final training loss. `RunSeeds.py` averages them over random seeds.

## Files

| File | What it does |
|---|---|
| `heat_pinn.py` | One training run per (Δx, Δt, D) with diagnostic plots (loss curve, slices, residual, 3D surface) |
| `RunSeeds.py` | Grid search over (Δx, Δt) and seeds; writes seed-averaged errors to `<out>/All_CSV_Files_AvgSeed/` |
| `All_CSV_Files_AvgSeed/` | Seed-averaged results for D = 1.0 used in the paper (121 (Δx, Δt) pairs) |
| `MATLAB_PINN_Data/` | Grids, exact solution and PINN predictions for Figure 2.2 |
| `ExplicitFDM_fig_2_1.m` | Figure 2.1: explicit finite-difference solution |
| `showpinn_fig_2_2.m` | Figure 2.2: PINN solution |
| `ContourConstantD_fig3_2.m` | Figure 3.2: error contours over (Δx, Δt) at fixed D, with log-log slopes |
| `post-process_fig_4.m` | Figures 4.1–4.2: log10(MSE) contours and MSE vs. Δx and Δt |
| `Contour9_25_24.m`, `mse_maxError_contour.m` | Earlier contour plots; their D = 0.5 and (D, Δt) input folders are not in the repo |

## Run

```bash
pip install -r requirements.txt
python heat_pinn.py --dx 0.1 --dt 0.05 --Therm_Diff 1.0 --out results
python RunSeeds.py --dx 0.1 0.2 --dt 0.1 0.2 --D 1.0 --seeds 0 1 2 --out results
```

Outputs go to `results/` (git-ignored). Run the MATLAB scripts from the repository root; they read
`All_CSV_Files_AvgSeed/` and `MATLAB_PINN_Data/`.

Reproduction check (Dec 2026, PyTorch 2.16, CPU): `RunSeeds.py --dx 0.2 --dt 0.2 --D 1.0 --seeds 0 1 2` gives an
overall MSE of 0.03598 vs. 0.03588 in the committed `avg_results_D=1.0_dx=0.2_dt=0.2.csv` (a different PyTorch
version and hardware, so the numbers are close but not bit-identical).
