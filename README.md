# Bike Share Demand — A8: Ensemble Learning for Complex Regression Modeling

**Author:** (Your Name)  
**Notebook:** `a08.ipynb`  
**Dataset:** Bike Sharing Demand (hourly) — `hour.csv` (UCI ML Repository)

---

## Project Summary

This notebook implements and compares three ensemble strategies — **Bagging**, **Boosting**, and **Stacking** — to predict hourly bike rentals (`cnt`).  
The goal is to minimize prediction error (RMSE) while respecting time-series constraints to avoid time leakage.  
The workflow includes feature engineering, baseline modeling, ensemble learning, hyperparameter tuning, visualization, and comparative evaluation.

**Main Results (Tuned Models):**
- Decision Tree (baseline, max_depth=6) RMSE: **109.6296**  
- Linear Regression RMSE: **164.4087**  
- Bagging Regressor RMSE: **100.3366**  
- Gradient Boosting Regressor (tuned) RMSE: **67.1967** ← **Best model**  
- Stacking Regressor (tuned) RMSE: **72.5369**

(Untuned versions are also explored for comparison.)

---

## Files in Repository

- `a08.ipynb` — Main Jupyter Notebook (code, visuals, and analysis).  
- `hour.csv` — Hourly-level bike-sharing dataset (from UCI ML Repository).  
- `day.csv` — Daily aggregated dataset (not required for this assignment).  
- `README.md` — This file.

---

## What Was Done

1. **Feature Engineering**
   - Chronological split: train = earliest 80%, test = latest 20% to prevent time leakage.  
   - Dropped irrelevant features: `instant`, `casual`, `registered`; dropped `dteday` after feature extraction.  
   - One-hot encoded categorical variables (`season`, `weathersit`).  
   - Created cyclical sin/cos encodings for `hr`, `mnth`, and `weekday` to capture periodicity.  
   - Scaling applied only inside model-specific pipelines (for `KNN` and `Linear Regression`).

2. **Exploratory Visualizations**
   - **Average rentals by hour** — shows strong daily commute peaks.  
   - **Heatmap (hour × weekday)** — highlights weekday commute vs weekend leisure patterns.

3. **Baselines**
   - Compared Decision Tree and Linear Regression.  
   - Chose **Decision Tree** (RMSE = 109.63) as baseline since it outperformed Linear Regression.

4. **Bagging**
   - Used `BaggingRegressor` with a Decision Tree base learner.  
   - Tuned `n_estimators` using `TimeSeriesSplit` (time-aware CV).  
   - RMSE improved to **100.33**, confirming variance reduction.

5. **Boosting**
   - Tuned `GradientBoostingRegressor` using `RandomizedSearchCV` with time-aware CV.  
   - Best parameters:  
     `{subsample: 0.6, n_estimators: 300, min_samples_leaf: 5, max_depth: 5, learning_rate: 0.1}`  
   - RMSE improved significantly to **67.20**, showing strong bias reduction.

6. **Stacking**
   - Base learners: KNN Regressor (with scaling), Bagging Regressor, Gradient Boosting (tuned).  
   - Meta-learner: Ridge Regression (tuned).  
   - Learned optimal weights:  
     `knn=0.04`, `bag≈0`, `gbr=0.95` → Meta-learner relied mostly on Gradient Boosting.  
   - Final RMSE: **72.54** (competitive but slightly above Boosting).

7. **Visual Diagnostics**
   - True vs Predicted scatter plots  
   - Residual distribution plots  
   - Time-series comparison plots  
   - Feature importance charts  
   - RMSE comparison bar charts (for tuned and untuned models)

---

## Why These Choices

- **Chronological split:** Prevents future data from leaking into training, ensuring realistic forecasting.  
- **One-hot encoding:** Prevents false ordinal relationships between categorical codes.  
- **Cyclical features:** Maintain smooth transitions in periodic data (e.g., hour 23 → 0).  
- **Scaling in pipelines:** Ensures KNN/Linear models perform correctly without affecting tree-based models.  
- **Time-aware CV:** Essential for sequential data to avoid lookahead bias.

---

## How to Run

1. Ensure dependencies below are installed.  
2. Keep `hour.csv` and `a08.ipynb` in the same directory.  
3. Open and execute all cells in order to reproduce results.

### Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
