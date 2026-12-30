# %% [markdown]
# # Subset search and choosing model size
# MATH 318 · Chapter 6 · Activity D
#
# Enumerate a small exact frontier, compare forward/backward paths, calculate
# all the original selection criteria, and repeat selection within validation.
# Data are new synthetic observations, not the original Credit/Hitters rows.

# %%
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, train_test_split

OUT = Path("outputs/subset-selection")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.hashsalt": "math318-subsets"})
rng = np.random.default_rng(6418)
common = rng.normal(size=160)
X = np.column_stack([common + 0.3 * rng.normal(size=160),
                     common + 0.3 * rng.normal(size=160), rng.normal(size=(160, 5))])
y = 1 + 3 * (X[:, 0] - X[:, 1]) + 0.8 * X[:, 2] + rng.normal(0, 0.6, 160)
p = X.shape[1]
names = [f"x{j + 1}" for j in range(p)]
dev_id, test_id = train_test_split(np.arange(len(y)), test_size=40, random_state=18)
X_dev, y_dev = X[dev_id], y[dev_id]
X_test, y_test = X[test_id], y[test_id]
assert not set(dev_id) & set(test_id)

# %% [markdown]
# ## 1. Search coefficients within a specified subset
# The intercept is always fitted. k counts predictor columns, while d=k+1
# counts mean-model parameters including the intercept. Distinguish the best
# subset at a FIXED k from the later choice of k. Ties use column order.

# %%
def fit_subset(features, response, columns):
    columns = tuple(sorted(columns))
    design = np.column_stack([np.ones(len(response)), features[:, columns]])
    beta, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Subset design must have full column rank.")
    rss = float(np.sum((response - design @ beta)**2))
    return {"columns": columns, "beta": beta, "rss": rss}

def predict_subset(fitted, features):
    return np.column_stack([np.ones(len(features)), features[:, fitted["columns"]]]) @ fitted["beta"]

def subset_paths(features, response):
    q = features.shape[1]
    all_fits = {columns: fit_subset(features, response, columns)
                for k in range(q + 1) for columns in combinations(range(q), k)}
    best = {k: min((fit for columns, fit in all_fits.items() if len(columns) == k),
                   key=lambda fit: (fit["rss"], fit["columns"])) for k in range(q + 1)}
    forward = {0: all_fits[()]}
    for k in range(q):
        current = forward[k]["columns"]
        choices = [all_fits[tuple(sorted((*current, j)))] for j in range(q) if j not in current]
        forward[k + 1] = min(choices, key=lambda fit: (fit["rss"], fit["columns"]))
    backward = {q: all_fits[tuple(range(q))]}
    for k in range(q, 0, -1):
        current = backward[k]["columns"]
        choices = [all_fits[tuple(j for j in current if j != dropped)] for dropped in current]
        backward[k - 1] = min(choices, key=lambda fit: (fit["rss"], fit["columns"]))
    return {"best": best, "forward": forward, "backward": backward}, all_fits

paths, all_fits = subset_paths(X_dev, y_dev)
path_rows = [{"method": method, "k": k, "d": k + 1,
    "columns": ", ".join(names[j] for j in fit["columns"]) or "intercept only",
    "rss": fit["rss"]} for method, path in paths.items() for k, fit in path.items()]
path_table = pd.DataFrame(path_rows).sort_values(["method", "k"])
print(path_table.to_string(index=False))

# %% [markdown]
# ## 2. Penalties, likelihood criteria, and adjusted R-squared
# Use one common full-model residual-variance estimate. The slide Cp/BIC scores
# are on an approximate error scale. Common-variance AIC has the same ranking
# as Cp; a likelihood that re-estimates variance in EACH candidate instead
# produces the profiled n*log(RSS/n) form. We display both conventions.

# %%
n_dev = len(y_dev)
sigma2 = paths["best"][p]["rss"] / (n_dev - p - 1)
tss = float(np.sum((y_dev - y_dev.mean())**2))
criteria_rows = []
for k, fit in paths["best"].items():
    d, rss = k + 1, fit["rss"]
    criteria_rows.append({"k": k, "d": d, "rss": rss,
        "cp": (rss + 2 * d * sigma2) / n_dev,
        "bic_error_scale": (rss + np.log(n_dev) * d * sigma2) / n_dev,
        "aic_common_variance": rss / sigma2 + 2 * d,
        "aic_profiled": n_dev * np.log(rss / n_dev) + 2 * (d + 1),
        "bic_profiled": n_dev * np.log(rss / n_dev) + np.log(n_dev) * (d + 1),
        "r2": 1 - rss / tss,
        "adjusted_r2": 1 - (rss / (n_dev - d)) / (tss / (n_dev - 1))})
criteria_table = pd.DataFrame(criteria_rows)
assert np.allclose(criteria_table.cp, sigma2 * criteria_table.aic_common_variance / n_dev)
print(criteria_table.round(4).to_string(index=False))

# %% [markdown]
# ## 3. Rebuild each path inside the training portion
# A fixed-k best subset is already outcome-adaptive. Reusing its full-data
# predictor list inside CV would leak validation responses. Rebuild all paths
# separately in each fold. Do the same for a single development-only split.

# %%
folds = list(KFold(5, shuffle=True, random_state=26).split(X_dev))
oof = {method: np.empty((n_dev, p + 1)) for method in paths}
fold_losses = {method: [] for method in paths}
fold_columns = []
for fold, (train, valid) in enumerate(folds, 1):
    local, _ = subset_paths(X_dev[train], y_dev[train])
    for method, path in local.items():
        predicted = np.column_stack([predict_subset(path[k], X_dev[valid]) for k in range(p + 1)])
        oof[method][valid] = predicted
        fold_losses[method].append(np.mean((y_dev[valid, None] - predicted)**2, axis=0))
        for k in range(p + 1):
            fold_columns.append({"fold": fold, "method": method, "k": k,
                "columns": ",".join(names[j] for j in path[k]["columns"])})
fit_id, valid_id = train_test_split(np.arange(n_dev), test_size=30, random_state=27)
validation_paths, _ = subset_paths(X_dev[fit_id], y_dev[fit_id])
cv_rows = []
for method in paths:
    losses = np.array(fold_losses[method])
    for k in range(p + 1):
        cv_rows.append({"method": method, "k": k,
            "training_mse": paths[method][k]["rss"] / n_dev,
            "validation_mse": np.mean((y_dev[valid_id] - predict_subset(validation_paths[method][k], X_dev[valid_id]))**2),
            "cv_mse": np.mean((y_dev - oof[method][:, k])**2),
            "heuristic_se": losses[:, k].std(ddof=1) / np.sqrt(len(folds))})
cv_table = pd.DataFrame(cv_rows).sort_values(["method", "k"])
one_se_rows = []
for method in paths:
    table = cv_table[cv_table.method == method]
    best_row = table.sort_values(["cv_mse", "k"]).iloc[0]
    threshold = float(best_row.cv_mse + best_row.heuristic_se)
    simpler = table[table.cv_mse <= threshold].sort_values("k").iloc[0]
    one_se_rows.append({"method": method, "minimum_k": int(best_row.k),
        "one_se_k": int(simpler.k), "threshold": threshold})
one_se_table = pd.DataFrame(one_se_rows)
print(one_se_table.to_string(index=False))

# %% [markdown]
# ## 4. Distinguish a size constraint from a size penalty
# A small exact l0 penalty path chooses k by minimizing best-RSS(k)+tau*k.
# This indexes candidates by a penalty, not by a promise that every k appears.
# The original lab uses a branch-and-bound package for a related path.

# %%
l0_rows = []
for tau in [0, 0.5, 1, 2, 4, 8, 16, 32]:
    k = min(range(p + 1), key=lambda size: (paths["best"][size]["rss"] + tau * size, size))
    l0_rows.append({"size_penalty": tau, "selected_k": k, "rss": paths["best"][k]["rss"]})
l0_table = pd.DataFrame(l0_rows)

# %% [markdown]
# ## 5. Freeze the method and size, then open the reserved test sample
# The primary rule uses minimum CV MSE across the three specified search
# procedures and sizes, breaking ties toward smaller k. The one-SE choice is
# shown as a separate parsimony heuristic, not silently substituted afterward.
# Fold errors overlap through training, so heuristic SE is not a calibrated CI.

# %%
selected = cv_table.sort_values(["cv_mse", "k", "method"]).iloc[0]
selected_method, selected_k = str(selected.method), int(selected.k)
final_fit = paths[selected_method][selected_k]
test_mse = float(np.mean((y_test - predict_subset(final_fit, X_test))**2))
print(f"Frozen {selected_method}, k={selected_k}; reserved-test MSE={test_mse:.4f}")

# %% [markdown]
# ## 6. Inspect search frontiers and selection criteria
# A frontier is conditional on model size. It is not evidence that the largest
# model predicts best. The graphs contain development evidence only.

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.scatter([len(c) for c in all_fits], [f["rss"] for f in all_fits.values()],
           s=12, color="#a8b8bd", alpha=.65, label="Every subset")
for method, color in [("best", "#00695c"), ("forward", "#a85b1a"), ("backward", "#685078")]:
    ax.plot(range(p + 1), [paths[method][k]["rss"] for k in range(p + 1)], "o-", color=color, label=method)
ax.set(xlabel="Predictor columns k (intercept additional)", ylabel="Development RSS", xticks=range(p + 1))
ax.legend(frameon=False, fontsize=9); fig.tight_layout()
fig.savefig(OUT / "subset-frontier.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg": plt.show()
plt.close(fig)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for method, color in [("best", "#00695c"), ("forward", "#a85b1a"), ("backward", "#685078")]:
    table = cv_table[cv_table.method == method]
    ax.plot(table.k, table.cv_mse, "o-", color=color, label=f"{method}: CV")
table = cv_table[cv_table.method == "best"]
ax.plot(table.k, table.training_mse, ":", color="#6d858e", label="Best: training")
ax.plot(table.k, table.validation_mse, "--", color="#00695c", label="Best: single validation")
ax.set(xlabel="Predictor columns k", ylabel="Mean squared error", xticks=range(p + 1))
ax.legend(frameon=False, fontsize=8); fig.tight_layout()
fig.savefig(OUT / "subset-validation.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg": plt.show()
plt.close(fig)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(criteria_table.k, criteria_table.cp, "o-", color="#00695c", label="Cp, error scale")
ax.plot(criteria_table.k, criteria_table.bic_error_scale, "s-", color="#a85b1a", label="BIC, slide error scale")
ax.set(xlabel="Predictor columns k", ylabel="Penalized score (smaller is better)", xticks=range(p + 1))
ax.legend(frameon=False); fig.tight_layout()
fig.savefig(OUT / "criteria-penalties.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg": plt.show()
plt.close(fig)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(criteria_table.k, criteria_table.r2, "o-", color="#6d858e", label="Training R-squared")
ax.plot(criteria_table.k, criteria_table.adjusted_r2, "s-", color="#00695c", label="Adjusted R-squared")
ax.set(xlabel="Predictor columns k", ylabel="Score (larger is better)", xticks=range(p + 1))
ax.legend(frameon=False); fig.tight_layout()
fig.savefig(OUT / "adjusted-r2.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg": plt.show()
plt.close(fig)

# %% [markdown]
# ## 7. Save and explain
# Identify the search method, criterion, parameter count, eligible rows, and
# limits. Do not compare different-dataset test MSEs across chapter activities.

# %%
path_table.to_csv(OUT / "subset-paths.csv", index=False)
criteria_table.to_csv(OUT / "criteria.csv", index=False)
cv_table.to_csv(OUT / "subset-cv.csv", index=False)
one_se_table.to_csv(OUT / "one-se-rule.csv", index=False)
l0_table.to_csv(OUT / "l0-penalty-path.csv", index=False)
pd.DataFrame(fold_columns).to_csv(OUT / "fold-selected-columns.csv", index=False)
data = pd.DataFrame(X, columns=names)
data["y"], data["split"] = y, np.where(np.isin(np.arange(len(y)), dev_id), "development", "test")
data.to_csv(OUT / "observations.csv", index=False)
summary = {"n_development": n_dev, "n_test": len(y_test), "predictor_columns": p,
    "exhaustive_models": 2**p, "stepwise_candidates": 1 + p * (p + 1) // 2,
    "sigma2_full": float(sigma2), "selected_method": selected_method, "selected_k": selected_k,
    "selected_cv_mse": float(selected.cv_mse), "test_mse": test_mse,
    "best_one_se_k": int(one_se_table.loc[one_se_table.method == "best", "one_se_k"].iloc[0])}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Saved to outputs/subset-selection/")

