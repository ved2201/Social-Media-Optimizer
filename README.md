# Social Media Advertising ROI Optimization

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.x-red)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comparative study of classical regression, metaheuristic, and mathematical programming methods for predicting and maximizing **Return on Investment (ROI)** in social media advertising campaigns. The project benchmarks OLS, Ridge, Lasso, PLS regression, Genetic Algorithms, Bayesian Optimization with XGBoost, and the Simplex Method on a real advertising dataset.

---

## Dataset

**Social_Media_Advertising.csv** — Each row is a campaign record with the following columns:

| Column | Description |
|---|---|
| `Engagement_Score` | 1–10 score measuring audience engagement |
| `Clicks` | Total ad clicks |
| `Impressions` | Total ad impressions |
| `Channel_Used` | Platform (Instagram, Facebook, Pinterest, etc.) |
| `Conversion_Rate` | Fraction of clicks converted |
| `Acquisition_Cost` | Cost per acquisition |
| `ROI` | **Target variable** — Return on Investment |
| `Target_Audience`, `Location`, `Language`, etc. | Demographic metadata |

> Place the dataset at `/content/Social_Media_Advertising.csv` (Google Colab) or update the `file_path` variable.

---

## Key Findings

**Feature Correlation with ROI:**

| Feature | Pearson r |
|---|---|
| `Engagement_Score` | **+0.355** |
| `Clicks` | +0.188 |
| `Impressions` | +0.166 |
| `Channel_Used` | −0.148 |

**F-test result:** Adding `Channel_Used` to the model is statistically significant (F = 574.95, p ≈ 6.19e-127), rejecting the null hypothesis that it doesn't improve the model.

---

## Methods & Results

| Method | Max Predicted ROI | Test R² |
|---|---|---|
| OLS Regression | 1.41 | ~0.13 |
| Ridge Regression (α=1.0) | 1.41 | ~0.13 |
| Lasso Regression (α=0.1) | 1.64 | ~0.13 |
| Genetic Algorithm (positive coef.) | 4768.80 | — |
| Bayesian Opt. + XGBoost | — | **0.332** |
| Simplex Method | **230** | — |

> The Genetic Algorithm result of 4768.80 uses maximum feature values and is an upper-bound estimate, not a real-world prediction.

---

## Installation

```bash
pip install pandas numpy scikit-learn statsmodels xgboost hyperopt matplotlib seaborn scipy
```

---

## Project Structure
.
├── Social_Media_Advertising.csv # Dataset
├── 01_eda_correlation.py # EDA, label encoding, correlation heatmap
├── 02_regression_models.py # OLS, PLS, Ridge, Lasso comparison
├── 03_hypothesis_testing.py # F-test for Channel_Used significance
├── 04_genetic_algorithm.py # GA-based coefficient optimization (v1 + v2)
├── 05_bayesian_xgboost.py # Bayesian hyperparameter tuning with XGBoost
├── 06_simplex_optimization.py # Linear programming via scipy.optimize.linprog
├── 07_roi_comparison_plot.py # Bar chart: ROI across all methods
└── README.md

text

---

## Quickstart

### 1. Feature Selection & Regression

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.cross_decomposition import PLSRegression

features = ['Engagement_Score', 'Clicks', 'Impressions', 'Channel_Used']
# Train/test split 80/20, random_state=42
```

### 2. Genetic Algorithm (Positive Coefficients)

```python
# Population: 100 individuals, 50 generations
# Crossover rate: 0.7, Mutation rate: 0.2
# Best coefficients: [0.037, 0.192, 0.013, 0.067]
```

### 3. Bayesian Optimization with XGBoost

```python
from hyperopt import fmin, tpe, hp, Trials
# Search space: learning_rate, n_estimators, max_depth,
#               subsample, colsample_bytree, gamma, alpha
# 100 evaluations → Best MSE: 4.038, R²: 0.332
```

### 4. Simplex / Linear Programming

```python
from scipy.optimize import linprog

# Objective: maximize ROI = 5·x1 + 1.5·x2 + 0.01·x3 − 10·x4
# Subject to: x1 ≤ 6, x2 ≤ 100, x3 ≤ 5000, x4 ≤ 1, x2 ≤ x3
# Optimal: x1=6, x2=100, x3=5000, x4=0 → Max ROI = 230
```

---

## Algorithm Comparison

**Linear Regression** finds exact analytical coefficients minimizing MSE. **Genetic Algorithms** explore a broad search space via crossover, mutation, and selection  they are global optimizers not constrained by regression assumptions. The **Simplex Method** (linear programming) provides a deterministic maximum within explicit domain constraints, making it the most interpretable optimization approach. **Bayesian Optimization** efficiently tunes XGBoost hyperparameters using a probabilistic surrogate model (TPE), yielding the best predictive accuracy (R² = 0.332).

---

## Known Issues / Notes

- Lasso convergence warning: increase `max_iter` in `Lasso(alpha=0.1, max_iter=10000)` to suppress the convergence warning
- `lambda_reg` is not a valid XGBoost parameter; use `reg_lambda` instead for L2 regularization
- GA v1 (unconstrained) converges to negative coefficients — use GA v2 with positive-only initialization

---

## License

MIT License. See [LICENSE](LICENSE) for details.
