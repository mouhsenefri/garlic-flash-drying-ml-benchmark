# Garlic flash drying: thin-layer and machine-learning benchmark

Code and data for the article:

> **Dual Kinetic Modeling of Garlic Flash Drying Using Thin-Layer and Machine Learning Models for Energy Efficiency Assessment.** *Applied Soft Computing* (under review).

This repository compares 15 machine-learning and deep-learning models with the Page thin-layer model using an 80/20 hold-out split, stratified five-fold cross-validation (CV) and leave-one-temperature-out validation (LOTO). It also includes the Pareto analysis used for model selection.

**Reviewers checking Table 8 should run script 04 first in a fresh copy of the repository.** Script 01 replaces the deposited models, scalers, predictions and reference metrics. Use a separate copy for retraining.

## Set up a CPU-only environment

Run the commands from the repository root. The training environment is documented in `requirements.txt` as Windows 11 Pro, Python 3.12, Intel Xeon w5-3423 and 32 GB RAM. The reported experiments used CPU only.

Use the package versions recorded with `pip freeze` in `requirements_exact.txt` for the closest match. The shorter `requirements.txt` lists the main dependencies and leaves some versions open. Choose one file per environment.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
$env:CUDA_VISIBLE_DEVICES = "-1"
.\.venv\Scripts\python.exe -m pip install -r requirements_exact.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe code/04_evaluate_saved_models.py
```

### Linux with Bash

```bash
python3.12 -m venv .venv
export CUDA_VISIBLE_DEVICES=-1
.venv/bin/python -m pip install -r requirements_exact.txt
.venv/bin/python -m pip check
.venv/bin/python code/04_evaluate_saved_models.py
```

Keep the same shell open for subsequent commands. Package availability may vary by platform. A successful `pip check` confirms that declared dependencies are satisfied. Numerical agreement is assessed separately below.

## Check Table 8 without retraining

Script 04 reconstructs the split from the original row order, MR quantile bins and seed 42. It loads the deposited models and scalers from `results/models/` and computes predictions for 12,922 training and 3,231 test observations.

1. Confirm that the output includes all 15 models and that the reference file `results/tables/holdout_metrics.csv` is present.
2. Inspect the maximum relative difference printed for each model. The script checks **Train_MSE, Test_MSE, Test_RMSE, Test_MAE and Test_R2** against the reference CSV. Its acceptance threshold is strictly below `1e-4` (0.01%) for each model.
3. Inspect `results/tables/holdout_metrics_from_saved_models.csv` for the full results. Each run replaces this output file. Compare Train_RMSE, Train_MAE and Train_R2 separately if needed.

This check covers the saved hold-out models. CV, LOTO and training times require separate evaluation. Running script 04 after script 01 checks the newly trained models against their own reference table.

## Refit the models and regenerate the figures

Use a separate working copy with its own environment. In the commands below, replace `python` with `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Linux if the environment is inactive. Keep GPU visibility disabled as shown above.

```bash
python code/01_ml_benchmark.py
python code/02_page_model.py
python code/03_pareto_selection.py
python code/05_paper_figures.py
```

- **01** trains the hold-out models and runs five CV folds and eight LOTO splits. For a hold-out-only run, set both `RUN_CROSS_VALIDATION` and `RUN_LOTO_VALIDATION` to `False` and stop after script 01. Existing CV and LOTO tables may still refer to an earlier run.
- **02** fits the Page model and uses the saved test indices and CV memberships. It can also run directly on the deposited split files.
- **03** uses the benchmark tables for Pareto selection.
- **05** uses the tables and saved models to generate figures. At 95 °C it uses the published Page parameters and scales the reference energy of 79.3 kJ by the ratio of predicted to reference residence time. The reference energy is an input to the script.

For an independent MATLAB fit of Table 7, run the following command from the repository root in MATLAB with the Statistics and Machine Learning Toolbox (`nlinfit`).

```matlab
run('code/matlab/page_per_temperature.m')
```

The MATLAB output is `results/tables/page_table7_per_temperature_matlab.csv`.

## Reproducibility and scope

- The benchmark uses seed 42. The hold-out split and five-fold CV are stratified by ten quantile bins of MR. Each LOTO split reserves one entire temperature for testing.
- Scalers are fitted on the training subset of each split. Errors are computed on the original MR scale.
- The Page script reads `results/tables/holdout_predictions_MR.csv` and `results/tables/cv_fold_membership.csv` to align the evaluation points with the ML benchmark.
- Retraining can yield numerical differences, especially for neural networks, because of library versions, CPU instructions and the order of floating-point operations. Training times depend on the hardware and system load.

## Repository structure

```
data/
  data.csv                       numerical dataset (16,153 observations)
code/
  01_ml_benchmark.py             15 ML/DL models: hold-out, 5-fold CV, LOTO
  02_page_model.py               Page model under the same three protocols
  03_pareto_selection.py         Pareto front and model selection (Figure 12)
  04_evaluate_saved_models.py    re-evaluates the deposited trained models (Table 8, no retraining)
  05_paper_figures.py            draws the ML figures of the paper and the residence time at 95 °C (Section 3.6)
  matlab/page_per_temperature.m  Page model fitted at each temperature (Table 7)
results/
  tables/                        CSV outputs (see the table below)
  figures/                       PNG figures
  models/                        trained hold-out models and scalers
requirements.txt  requirements_exact.txt  LICENSE  CITATION.cff
```

## Data

`data/data.csv` (semicolon separator, decimal comma) contains the moisture
ratio of garlic powder computed by a one-dimensional flash-dryer model at eight
inlet-air temperatures (60–95 °C, 5 °C steps).

| Column | Description | Unit |
|---|---|---|
| `T` | inlet-air temperature | °C |
| `t` | drying (residence) time | s |
| `MR` | moisture ratio, MR = (MC − MC_eq)/(MC_in − MC_eq) | – |

| T (°C) | 60 | 65 | 70 | 75 | 80 | 85 | 90 | 95 | Total |
|---|---|---|---|---|---|---|---|---|---|
| Observations | 1717 | 1806 | 1888 | 1970 | 2061 | 2149 | 2238 | 2324 | 16,153 |

Operating conditions: air velocity 7.2 m/s, garlic flow rate 20 kg/h, initial
moisture content 0.145 kg/kg db, particle diameter 300 µm, dryer 0.2 m × 1.7 m
(Table 3 of the paper). The model equations were integrated with MATLAB ode45
(RelTol = 1e-3, AbsTol = 1e-6).

**Scope of the dataset.** The one-dimensional MATLAB flash-dryer simulator was developed with an industrial partner and is subject to confidentiality commitments. Its source code is excluded from this repository. Section 2.2 of the manuscript cites the equations and validation studies. The supplied dataset supports the kinetic benchmark. Regenerating the underlying simulations requires the original simulator or an independent implementation.

## Correspondence with the paper

| Paper | File |
|---|---|
| Table 6 – model configuration | `results/tables/hyperparameters_table.csv` |
| Table 7 – Page model at each temperature (Python) | `results/tables/page_table7_per_temperature.csv` |
| Table 8 – hold-out performance | `results/tables/holdout_metrics.csv` |
| Table 9 – 5-fold cross-validation | `results/tables/cv_results_5fold.csv` (per fold: `cv_results_per_fold.csv`) |
| Table 10, Figure 6 – LOTO R² per temperature | `results/tables/loto_validation_results.csv`, `loto_validation_summary.csv` |
| Table 11, Figure 7 – training time | `results/tables/computational_cost.csv` |
| Table 12 – Page vs ML under the same protocols | `results/tables/page_protocols_summary.csv`, `page_loto_per_temperature.csv` |
| Figure 12 – model selection (Pareto front) | `results/figures/Figure_model_selection.png`, `results/tables/pareto_table.csv` |
| Other ML figures of the paper (hold-out errors, CV, LOTO heatmap, training time, radar, appendix profiles and residuals) | `results/figures/paper/` |
| Section 3.6 – residence time and energy at 95 °C | `results/tables/residence_time_95C.csv`, `results/figures/paper/Figure13_energy_requirement.png` |

## License

The code is released under the MIT License (see `LICENSE`). The dataset is available under CC BY 4.0.

## Citation

Please cite the manuscript identified above when using this work. The final bibliographic details will be added after publication.
