# Garlic flash drying: thin-layer and machine-learning benchmark

Code and data for the article:

> \*\*Dual Kinetic Modeling of Garlic Flash Drying Using Thin-Layer and Machine Learning Models for Energy Efficiency Assessment.\*\* \*Applied Soft Computing\* (under review).

The repository reproduces the kinetic-modeling results of the paper:
fifteen machine-learning / deep-learning models and the Page thin-layer model,
evaluated under the same three protocols (hold-out, stratified 5-fold
cross-validation, leave-one-temperature-out), and the Pareto-based model selection.

## Repository structure

```
data/
  data.csv                       numerical dataset (16,153 observations)
code/
  01\_ml\_benchmark.py             15 ML/DL models: hold-out, 5-fold CV, LOTO
  02\_page\_model.py               Page model under the same three protocols
  03\_pareto\_selection.py         Pareto front and model selection (Figure 12)
  04\_evaluate\_saved\_models.py    re-evaluates the deposited trained models (exact Table 8, no retraining)
  05\_paper\_figures.py            draws the ML figures of the paper and the residence time at 95 °C (Section 3.6)
  matlab/page\_per\_temperature.m  Page model fitted at each temperature (Table 7)
results/
  tables/                        CSV outputs (see the table below)
  figures/                       PNG figures
  models/                        trained hold-out models and scalers
requirements.txt  LICENSE  CITATION.cff
```

## Data

`data/data.csv` (semicolon separator, decimal comma) contains the moisture
ratio of garlic powder computed by a one-dimensional flash-dryer model at eight
inlet-air temperatures (60–95 °C, 5 °C steps).

|Column|Description|Unit|
|-|-|-|
|`T`|inlet-air temperature|°C|
|`t`|drying (residence) time|s|
|`MR`|moisture ratio, MR = (MC − MC\_eq)/(MC\_in − MC\_eq)|–|

|T (°C)|60|65|70|75|80|85|90|95|Total|
|-|-|-|-|-|-|-|-|-|-|
|Observations|1717|1806|1888|1970|2061|2149|2238|2324|16,153|

Operating conditions: air velocity 7.2 m/s, garlic flow rate 20 kg/h, initial
moisture content 0.145 kg/kg db, particle diameter 300 µm, dryer 0.2 m × 1.7 m
(Table 3 of the paper). The model equations were integrated with MATLAB ode45
(RelTol 10⁻³, AbsTol 10⁻⁶).

**Flash-dryer model.** The MATLAB source code of the one-dimensional
flash-dryer model is not included: it was developed within a collaborative
project with an industrial partner and is subject to confidentiality
commitments. Its equations and validation are published in the references
cited in Section 2.2 of the paper. Because the complete generated dataset is
provided, all kinetic and machine-learning results can be reproduced without
running the dryer model.

## How to run

```bash
pip install -r requirements.txt
python code/01\_ml\_benchmark.py      # long: CV and LOTO retrain the 15 models 13 times
python code/02\_page\_model.py        # needs the split files written by step 1
python code/03\_pareto\_selection.py  # needs the tables written by step 1
python code/04\_evaluate\_saved\_models.py  # a few minutes, no retraining
python code/05\_paper\_figures.py          # figures in results/figures/paper/
```

The scripts can be run from any folder; paths are relative to the repository.
In `01\_ml\_benchmark.py`, `RUN\_CROSS\_VALIDATION` and `RUN\_LOTO\_VALIDATION` can
be set to `False` to run the hold-out part only.

## Correspondence with the paper

|Paper|File|
|-|-|
|Table 6 – model configuration|`results/tables/hyperparameters\_table.csv`|
|Table 7 – Page model at each temperature|`results/tables/page\_table7\_per\_temperature.csv`|
|Table 8 – hold-out performance|`results/tables/holdout\_metrics.csv`|
|Table 9 – 5-fold cross-validation|`results/tables/cv\_results\_5fold.csv` (per fold: `cv\_results\_per\_fold.csv`)|
|Table 10, Figure 6 – LOTO R² per temperature|`results/tables/loto\_validation\_results.csv`, `loto\_validation\_summary.csv`|
|Table 11, Figure 7 – training time|`results/tables/computational\_cost.csv`|
|Table 12 – Page vs ML under the same protocols|`results/tables/page\_protocols\_summary.csv`, `page\_loto\_per\_temperature.csv`|
|Figure 12 – model selection (Pareto front)|`results/figures/Figure\_model\_selection.png`, `results/tables/pareto\_table.csv`|
|Other ML figures of the paper (hold-out errors, CV, LOTO heatmap, training time, radar, appendix profiles and residuals)|`results/figures/paper/`|
|Section 3.6 – residence time and energy at 95 °C|`results/tables/residence\_time\_95C.csv`, `results/figures/paper/Figure13\_energy\_requirement.png`|

## Reproducibility

* Random seed 42 for Python, NumPy, TensorFlow, scikit-learn, XGBoost and LightGBM.
* Hold-out split 80/20 (12,922 / 3,231 observations) and 5-fold CV, both stratified on ten equal-frequency bins of MR.
* Scalers fitted on the training part of each split; metrics computed in MR units.
* Test indices and fold membership are saved (`holdout\_predictions\_MR.csv`, `cv\_fold\_membership.csv`) and reused by the Page script, so that all models are evaluated on the same points.
* **Exact check of the reported values (recommended for reviewers).** `python code/04\_evaluate\_saved\_models.py` loads the trained hold-out models and scalers deposited in `results/models/`, predicts the same 3,231 test points and writes `results/tables/holdout\_metrics\_from\_saved\_models.csv`. It reproduces the hold-out table of the paper (Table 8) without retraining; the script prints the relative difference with `holdout\_metrics.csv` (below 1e-4 on Windows and Linux).
* **Retraining.** Tree-based models and the Page model are deterministic and give the same values when `01\_ml\_benchmark.py` is run again. Neural networks retrained on different hardware or library versions give slightly different values (floating-point order of operations, oneDNN), so their CV and LOTO values are reproduced only approximately. Running `01\_ml\_benchmark.py` again overwrites `results/models/`: keep a copy of the deposited folder.

## License

Code: MIT (see `LICENSE`). Data: CC BY 4.0.

## Citation

will be added after the publication phase

