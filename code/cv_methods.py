# %% [markdown]
# # Cross-validation: leave one out, leave a fold out
# MATH 318 · Chapter 5 · Activity A
#
# Connect the original validation, K-fold, LOOCV, and classification slides.
# These independent synthetic examples study resampling estimates. They do not
# claim a final independently tested winning model. No data download is needed.

# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("outputs/cv-methods")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.hashsalt": "math318-cv"})

# %% [markdown]
# ## 1. Fix the feature map and fit least squares
# The 80 observations are independent. Polynomial powers are fixed functions
# of x; no response-based feature choice occurs before validation. The QR
# factorization supplies the leverage values without constructing a full hat
# matrix. **Predict:** what does a leverage near one do to the LOO residual?

# %%
rng = np.random.default_rng(5318)
X = rng.uniform(-1, 1, 80)
y = 1 + 1.5 * X - 2 * X**2 + rng.normal(0, 0.55, len(X))

def least_squares(design, response):
    beta, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("The least-squares design must have full column rank.")
    return beta

degrees = range(1, 6)
cv_rows, loo_direct, loo_shortcut, leverages = [], {}, {}, {}
for degree in degrees:
    design = np.vander(X, N=degree + 1, increasing=True)
    beta = least_squares(design, y)
    q, _ = np.linalg.qr(design, mode="reduced")
    h = (q**2).sum(axis=1)
    assert np.all(1 - h > 1e-10)
    shortcut = (y - design @ beta) / (1 - h)
    direct = np.empty(len(y))
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        deleted_beta = least_squares(design[train], y[train])
        direct[i] = y[i] - design[i] @ deleted_beta
    loo_direct[degree], loo_shortcut[degree], leverages[degree] = direct, shortcut, h
    row = {"degree": degree, "training_mse": np.mean((y - design @ beta)**2),
           "loocv_mse": np.mean(direct**2),
           "shortcut_max_difference": np.max(np.abs(shortcut - direct))}
    for k in (5, 10):
        predictions = np.empty(len(y))
        for train, valid in KFold(k, shuffle=True, random_state=17).split(X):
            predictions[valid] = design[valid] @ least_squares(design[train], y[train])
        row[f"cv{k}_mse"] = np.mean((y - predictions)**2)
    cv_rows.append(row)
cv_table = pd.DataFrame(cv_rows)
print(cv_table.round(6).to_string(index=False))
assert np.allclose(np.concatenate(list(loo_direct.values())),
                   np.concatenate(list(loo_shortcut.values())), rtol=1e-8, atol=1e-9)

# %% [markdown]
# ## 2. Read the shortcut as a mathematical statement
# For this fixed full-rank least-squares design, deleted residual i equals the
# full-fit residual divided by (1 - h_i). The shortcut saves n separate fits per
# degree. It does not justify learning predictors from all responses before CV.
# **Check:** sum the leverages and compare with the number of columns.

# %%
leverage_check = pd.DataFrame({"degree": list(degrees),
    "sum_leverage": [leverages[d].sum() for d in degrees],
    "design_columns": [d + 1 for d in degrees],
    "max_leverage": [leverages[d].max() for d in degrees]})
print(leverage_check.round(6).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.2, 4.2))
for column, label, marker, color in [
    ("training_mse", "Training", "o", "#6d858e"),
    ("cv5_mse", "5-fold CV", "s", "#00695c"),
    ("cv10_mse", "10-fold CV", "^", "#a85b1a"),
    ("loocv_mse", "LOOCV", "D", "#685078")]:
    ax.plot(cv_table.degree, cv_table[column], marker=marker, label=label, color=color)
ax.set(xlabel="Polynomial degree", ylabel="Mean squared error", xticks=list(degrees))
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "cv-comparison.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg":
    plt.show()
plt.close(fig)

# %% [markdown]
# ## 3. Change the partition, keep the observations
# Repeat five-fold CV for the fixed degree-2 procedure using 20 seeds. The
# spread describes sensitivity to partitioning this one dataset. It is not a
# confidence interval from 20 independent population samples. Do not choose
# the seed that gives the smallest error and discard the others.

# %%
design = np.vander(X, N=3, increasing=True)
partition_rows = []
for seed in range(20):
    prediction = np.empty(len(y))
    for train, valid in KFold(5, shuffle=True, random_state=seed).split(X):
        prediction[valid] = design[valid] @ least_squares(design[train], y[train])
    partition_rows.append({"seed": seed, "mse": np.mean((y - prediction)**2)})
partition_results = pd.DataFrame(partition_rows)
print("Partition MSE range:", partition_results.mse.min(), partition_results.mse.max())

# %% [markdown]
# ## 4. Classification changes the loss, not the held-out principle
# Generate a separate binary-response example. Stratification is a practical
# implementation choice to retain both classes in the folds. The folds have
# unequal sizes, so compare pooled error with the size-weighted fold average.
# A fixed logistic-regression pipeline is compared with a majority-class rule.
# Every scaler and model is fitted using that fold's training observations.

# %%
class_rng = np.random.default_rng(5319)
class_X = class_rng.normal(size=(153, 2))
probability = 1 / (1 + np.exp(-(0.2 + 1.4 * class_X[:, 0] - 0.9 * class_X[:, 1])))
class_y = class_rng.binomial(1, probability)
class_folds = list(StratifiedKFold(5, shuffle=True, random_state=21).split(class_X, class_y))
# The default L2 penalty is alpha=1 in current scikit-learn and C=1 in older versions.
classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
class_prediction = np.full(len(class_y), -1)
baseline_prediction = np.full(len(class_y), -1)
class_seen = np.zeros(len(class_y), dtype=int)
class_rows = []
for fold, (train, valid) in enumerate(class_folds, 1):
    fitted = clone(classifier).fit(class_X[train], class_y[train])
    baseline = DummyClassifier(strategy="most_frequent").fit(class_X[train], class_y[train])
    class_prediction[valid] = fitted.predict(class_X[valid])
    baseline_prediction[valid] = baseline.predict(class_X[valid])
    class_seen[valid] += 1
    mistakes = int(np.sum(class_prediction[valid] != class_y[valid]))
    class_rows.append({"fold": fold, "validation_rows": len(valid), "mistakes": mistakes,
                       "error_rate": mistakes / len(valid)})
class_table = pd.DataFrame(class_rows)
classification_error = float(np.mean(class_prediction != class_y))
weighted_error = float(np.average(class_table.error_rate, weights=class_table.validation_rows))
baseline_error = float(np.mean(baseline_prediction != class_y))
assert np.all(class_seen == 1) and np.isclose(classification_error, weighted_error)
print(class_table.round(4).to_string(index=False))
print(f"Pooled error: {classification_error:.4f} | Majority baseline: {baseline_error:.4f}")

# %% [markdown]
# ## 5. Save the comparison and explain its limits
# Explain why degree selection using these scores is different from a final
# independent test. For classification, state the loss and how unequal folds
# are weighted. For repeated partitions, state what was held fixed.

# %%
cv_table.to_csv(OUT / "cv-comparison.csv", index=False)
leverage_check.to_csv(OUT / "leverage-check.csv", index=False)
partition_results.to_csv(OUT / "partition-sensitivity.csv", index=False)
class_table.to_csv(OUT / "classification-folds.csv", index=False)
pd.DataFrame({"x": X, "y": y}).to_csv(OUT / "cv-observations.csv", index=False)
pd.DataFrame({"x1": class_X[:, 0], "x2": class_X[:, 1], "y": class_y}).to_csv(OUT / "classification-observations.csv", index=False)
summary = {"n_regression": len(y), "n_classification": len(class_y),
    "loo_max_difference": float(cv_table.shortcut_max_difference.max()),
    "classification_error": classification_error, "classification_baseline_error": baseline_error,
    "partition_mse_min": float(partition_results.mse.min()),
    "partition_mse_max": float(partition_results.mse.max())}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Saved to outputs/cv-methods/")

