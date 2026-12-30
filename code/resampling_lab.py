# %% [markdown]
# # Resampling and model selection
# MATH 318 · Guided pilot lab · Python
#
# **Question:** How can a model fit beautifully and still fail on new data?
# Run the cells in order. Pause at each question before reading the output.
# All observations are synthetic; they are not measurements from a real study.
# The script and notebook contain the same code. Outputs are saved to `outputs/`
# in the current working folder. No internet access or external data is needed.

# %%
from pathlib import Path
import json
import platform

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130,
                     "svg.hashsalt": "math318-pilot"})
print("Python", platform.python_version(), "| scikit-learn", sklearn.__version__)

# %% [markdown]
# ## 1. Define the experiment
# We simulate independent observations from a curved relationship with noise.
# Knowing the simulation rule helps us interpret the experiment; we do not use
# that rule to select the fitted model. The random seed makes this one sample
# reproducible. It does not make its conclusions universal.

# %%
rng = np.random.default_rng(318)
n = 160
X = rng.uniform(-1, 1, size=(n, 1))
y = 1 + 1.6 * X[:, 0] - 2.8 * X[:, 0] ** 2 + rng.normal(0, 0.65, n)
row_id = np.arange(n)
assert X.shape == (160, 1) and y.shape == (160,)
assert np.isfinite(X).all() and np.isfinite(y).all()

# %% [markdown]
# ## 2. Reserve the test set before comparing models
# The 120 development observations support fitting and selection. The 40 test
# observations are reserved for one final evaluation of the selected procedure.
# **Pause:** What would be wrong with choosing a degree using test-set MSE?

# %%
dev_id, test_id = train_test_split(row_id, test_size=40, random_state=18)
assert len(set(dev_id) & set(test_id)) == 0
assert len(dev_id) + len(test_id) == n
X_dev, y_dev = X[dev_id], y[dev_id]
X_test, y_test = X[test_id], y[test_id]
print(f"Development: {len(dev_id)} | Reserved test: {len(test_id)}")

def polynomial_model(degree):
    # The fitted scaler belongs inside each resampling fit.
    # With unpenalized least squares, scaling mostly affects numerical
    # conditioning; the later AI audit uses a supervised selection step
    # to demonstrate consequential leakage directly.
    return make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression(),
    )

# %% [markdown]
# ## 3. Meeting 1: one validation split
# Split only the development observations again: 90 fitting rows and 30
# validation rows. Compare three degrees fixed in advance: 1, 2, and 12.
# **Predict first:** Which degree should have the smallest training error?
# Must it also have the smallest validation error?

# %%
fit_id, valid_id = train_test_split(np.arange(len(dev_id)), test_size=30,
                                   random_state=27)
holdout_rows = []
for degree in (1, 2, 12):
    fitted = polynomial_model(degree).fit(X_dev[fit_id], y_dev[fit_id])
    holdout_rows.append({
        "degree": degree,
        "training_mse": mean_squared_error(y_dev[fit_id], fitted.predict(X_dev[fit_id])),
        "validation_mse": mean_squared_error(y_dev[valid_id], fitted.predict(X_dev[valid_id])),
    })
holdout_results = pd.DataFrame(holdout_rows)
print(holdout_results.round(4).to_string(index=False))

# %% [markdown]
# ## 4. Meeting 2: five-fold cross-validation
# We replace the single validation split with five folds of the development
# sample. Each candidate uses the same folds. Every development observation is
# held out once per candidate, and its prediction comes from a model that did
# not fit that fold. The entire pipeline is refitted in each training fold.
#
# Scikit-learn returns *negative* MSE because its scoring convention rewards
# larger values. We negate those scores to recover positive MSE.
# All folds here have 24 observations, so the unweighted mean of fold MSEs is
# also the MSE across the 120 out-of-fold predictions.

# %%
folds = list(KFold(n_splits=5, shuffle=True, random_state=63).split(X_dev))
seen = np.concatenate([valid for train, valid in folds])
assert np.array_equal(np.sort(seen), np.arange(len(X_dev)))
assert all(len(set(train) & set(valid)) == 0 for train, valid in folds)

degrees = list(range(1, 13))
cv_rows = []
fitted_candidates = {}
for degree in degrees:
    candidate = polynomial_model(degree)
    fold_mse = -cross_val_score(candidate, X_dev, y_dev, cv=folds,
                                scoring="neg_mean_squared_error", error_score="raise")
    fitted = clone(candidate).fit(X_dev, y_dev)
    fitted_candidates[degree] = fitted
    cv_rows.append({
        "degree": degree,
        "training_mse": mean_squared_error(y_dev, fitted.predict(X_dev)),
        "cv_mse": float(fold_mse.mean()),
        **{f"fold_{i + 1}_mse": value for i, value in enumerate(fold_mse)},
    })
cv_results = pd.DataFrame(cv_rows)
baseline_cv_mse = float((-cross_val_score(
    DummyRegressor(strategy="mean"), X_dev, y_dev, cv=folds,
    scoring="neg_mean_squared_error", error_score="raise")).mean())
print(cv_results[["degree", "training_mse", "cv_mse"]].round(4).to_string(index=False))
print(f"Mean-prediction baseline CV MSE: {baseline_cv_mse:.4f}")

# %% [markdown]
# ## 5. Read the evidence before opening the test set
# Choose the smallest CV MSE; use the lower degree if scores tie exactly.
# The selected CV score has been used for tuning. It is not an untouched final
# performance estimate. Closely competing scores are not proof of a meaningful
# difference. The plot contains no test errors.
#
# **Discuss:** Why do the 90-row training MSEs from Meeting 1 differ from the
# 120-row training MSEs here? What can one sample tell us about future samples?

# %%
selected_degree = int(cv_results.sort_values(["cv_mse", "degree"]).iloc[0]["degree"])
selected_cv_mse = float(cv_results.loc[cv_results.degree == selected_degree, "cv_mse"].iloc[0])
print(f"Selected using development data only: degree {selected_degree}")

fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(degrees, cv_results.training_mse, "o-", color="#00695c", label="Training MSE (120 rows)")
ax.plot(degrees, cv_results.cv_mse, "s-", color="#a85b1a", label="Five-fold CV MSE")
ax.axhline(baseline_cv_mse, color="#65757d", linestyle="--", label="Mean baseline (CV)")
ax.axvline(selected_degree, color="#65757d", linewidth=1, linestyle=":")
ax.set(xlabel="Polynomial degree", ylabel="Mean squared error", xticks=degrees,
       title="Better training fit does not guarantee better prediction")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "model-selection.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg":
    plt.show()
plt.close(fig)

# %% [markdown]
# ## 6. Freeze the choice, then evaluate once
# Before running: write down the selected degree, scoring rule, and pipeline.
# Refit that pipeline on all 120 development rows, then evaluate the reserved
# 40 rows. Do not return to choosing a degree after seeing this output.
# A single test MSE is a noisy estimate for this fitted model under the simulated
# sampling conditions. It establishes neither universal superiority nor causation.

# %%
final_model = polynomial_model(selected_degree).fit(X_dev, y_dev)
test_mse = float(mean_squared_error(y_test, final_model.predict(X_test)))
print(f"Frozen degree: {selected_degree} | Reserved-test MSE: {test_mse:.4f}")

# %% [markdown]
# ## 7. Save an evidence bundle
# These files record the sample split, comparisons, and frozen final result.
# The complete synthetic dataset is included for reproducibility. The test-set
# boundary is a learning protocol, not a technical access restriction.
#
# **Your four-sentence conclusion:** State the prediction task; justify the
# choice from development evidence; report the reserved-test result; give one
# limitation. Do not claim that the smallest training error is the best model.

# %%
holdout_results.to_csv(OUTPUT_DIR / "holdout-results.csv", index=False)
cv_results.to_csv(OUTPUT_DIR / "cv-results.csv", index=False)
data = pd.DataFrame({"row_id": row_id, "x": X[:, 0], "y": y,
                     "split": np.where(np.isin(row_id, dev_id), "development", "test")})
data.to_csv(OUTPUT_DIR / "synthetic-observations.csv", index=False)
summary = {"seed": 318, "n": n, "n_development": len(dev_id), "n_test": len(test_id),
           "selected_degree": selected_degree, "selected_cv_mse": selected_cv_mse,
           "baseline_cv_mse": baseline_cv_mse, "test_mse": test_mse,
           "python": platform.python_version(), "numpy": np.__version__,
           "pandas": pd.__version__, "scikit_learn": sklearn.__version__}
(OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Saved evidence bundle to outputs/")

