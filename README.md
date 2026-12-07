# Turbofan Engine Remaining Useful Life (RUL) Prediction

Neural Networks course project, Częstochowa University of Technology.
Author: Ronghui Zhu

This project predicts the remaining useful life (RUL) of turbofan engines from sensor data
and asks one question: **on NASA C-MAPSS FD001, do neural sequence models (LSTM, 1D-CNN)
outperform gradient-boosted trees on hand-crafted window features?**

All four models share the same preprocessing, the same engine-wise train/validation split
and the same evaluation protocol, so differences in results come from the models alone.

## Results

Test set: 100 engines, last window of each engine, evaluated against the true (uncapped) RUL.
Mean ± standard deviation over 5 random seeds.

| Model    | Input                   | Test RMSE (cycles) | Test NASA Score |
|----------|-------------------------|--------------------|-----------------|
| LightGBM | Window statistics (84)  | 16.10 ± 0.12       | 503 ± 21        |
| XGBoost  | Window statistics (84)  | 16.55 ± 0.14       | 570 ± 26        |
| LSTM     | Raw windows (30 × 14)   | 19.02 ± 1.05       | 1129 ± 276      |
| 1D-CNN   | Raw windows (30 × 14)   | 23.63 ± 0.72       | 2915 ± 794      |

Main findings:

- With this setup, the neural networks did not outperform the tree models. LightGBM was the
  most accurate and the most stable across seeds.
- All models are accurate close to failure (mean error within ±2 cycles for true RUL ≤ 25 for
  LightGBM and LSTM) but overestimate RUL for engines that still look healthy: about 70% of
  test engines receive late predictions.
- SHAP analysis shows that LightGBM relies mostly on the rate of change of the sensors
  (slope features: 45.6% of total importance), and that s_11 is the most important sensor.

Full numbers: `results/all_results.csv`.

## Method

1. **EDA** (`notebooks/01_eda.ipynb`): 14 of 21 sensors kept; constant and near-constant
   sensors and the three operational settings removed (FD001 has a single operating condition).
2. **Preprocessing** (`src/data.py`):
   - RUL label = last recorded cycle − current cycle, clipped at 160 (piecewise-linear target).
   - Train/validation split by whole engines (80 / 20) to avoid leakage.
   - Standardization fitted on the training engines only.
   - Sliding windows of 30 cycles (upper bound: 31, the shortest test trajectory).
3. **Hyperparameter selection** (`notebooks/02_baselines.ipynb`): window length and RUL cap
   chosen on validation data only. Validation engines are truncated at cut points sampled from
   the test trajectory lengths to mimic the test protocol. The cap was selected with 5-fold
   GroupKFold cross-validation and the one-standard-error rule.
4. **Models**: LightGBM and XGBoost on window statistics (`src/features.py`);
   LSTM and 1D-CNN in PyTorch (`src/models.py`, `src/train.py`) with MSE loss, Adam and early
   stopping. Each model trained with 5 seeds.
5. **Evaluation**: RMSE (primary) and the asymmetric NASA scoring function
   (Saxena et al., 2008), error analysis by true-RUL bins, and SHAP for LightGBM.

## Data

NASA C-MAPSS "Turbofan Engine Degradation Simulation Data Set"
(A. Saxena and K. Goebel, 2008, NASA Ames Prognostics Data Repository), available from the
[NASA Prognostics Data Repository](https://data.phmsociety.org/nasa/).
Note: use the original data set, not "Turbofan Engine Degradation Simulation Data Set 2" (N-CMAPSS).

Place these three files in `data/raw/` (raw data is not tracked in this repository):

```
data/raw/train_FD001.txt
data/raw/test_FD001.txt
data/raw/RUL_FD001.txt
```

## How to reproduce

Developed with Python 3.14 on macOS (Apple M3).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, LightGBM needs OpenMP: `brew install libomp`.

Run the notebooks in order:

1. `notebooks/01_eda.ipynb`
2. `notebooks/02_baselines.ipynb` (preprocessing, tuning, tree models, SHAP)
3. `notebooks/03_neural_nets.ipynb` (LSTM, 1D-CNN, comparison)

LightGBM and PyTorch are kept in separate notebooks: loading both in one process caused the
LightGBM training to hang on macOS.

## Repository structure

```
notebooks/   experiments and figures
src/         data loading, preprocessing, features, models, training, metrics
results/     result tables (CSV), figures, trained neural-network weights
```

## Limitations

- Only the FD001 subset (one operating condition, one fault mode); simulated data.
- Window length (30) is close to its upper bound (31), so longer windows could not be tested.
- The validation split has only 20 engines; differences smaller than the split-to-split
  variability (about 2.4 RMSE in cross-validation) are not conclusive.
- Model hyperparameters (tree depth, number of leaves, network size) were not tuned.
- The truncated validation protocol only approximates how the official test trajectories were cut.
- All models tend to overestimate RUL for healthy-looking engines, the more dangerous direction
  for maintenance planning.
