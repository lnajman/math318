"""MATH 318: instructor-authored example of a plausible AI-generated analysis.

INTENTIONALLY FLAWED. This script runs; its predictive claim is invalid.
It uses a separate synthetic dataset, not the main lab's reserved test sample.
Read pilot/ai-review.html before running it. No external files are needed.
"""
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(902)
X = rng.normal(size=(120, 400))
y = rng.normal(size=120)  # generated independently of every predictor
folds = list(KFold(n_splits=5, shuffle=True, random_state=14).split(X))

# Audit these two lines: what information is used before the folds are fitted?
selected = SelectKBest(score_func=f_regression, k=15).fit_transform(X, y)
scaled = StandardScaler().fit_transform(selected)
claimed_mse = -cross_val_score(Ridge(alpha=10), scaled, y, cv=folds,
                               scoring="neg_mean_squared_error", error_score="raise").mean()
baseline_mse = -cross_val_score(DummyRegressor(strategy="mean"), X, y, cv=folds,
                                scoring="neg_mean_squared_error", error_score="raise").mean()
print(f"Reported CV MSE: {claimed_mse:.4f}")
print(f"Mean baseline CV MSE: {baseline_mse:.4f}")
print("Illustrative flawed claim: 'The model predicts noise better than the mean.'")
print("A plausible score does not establish that this procedure was evaluated correctly.")

