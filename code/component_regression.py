# %% [markdown]
# # PCR and PLS: choosing a regression subspace
# MATH 318 · Chapter 6 · Activity F
#
# New synthetic observations; no original advertising or Hitters data.
# Refit standardization and component construction inside every fold. The
# predictor-variance explanation of PCA never uses response values.

# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline

OUT = Path("outputs/component-regression")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.hashsalt": "math318-components"})
rng = np.random.default_rng(6422)
latent = rng.normal(size=(160, 3))
X = np.column_stack([latent[:, j // 2] + .3 * rng.normal(size=160) for j in range(6)])
y = 1 + 2 * latent[:, 0] + 2.5 * (X[:, 2] - X[:, 3]) + rng.normal(0, .8, 160)
p = X.shape[1]
dev_id, test_id = train_test_split(np.arange(len(y)), test_size=40, random_state=22)
X_dev, y_dev = X[dev_id], y[dev_id]
X_test, y_test = X[test_id], y[test_id]
folds = list(KFold(5, shuffle=True, random_state=30).split(X_dev))

def fit_components(method, m, features, response):
    if method == "PCR":
        return make_pipeline(StandardScaler(), PCA(n_components=m, svd_solver="full"),
                             LinearRegression()).fit(features, response)
    if method == "PLS":
        # X is scaled in this fold; scale=False avoids scaling X/y again.
        return make_pipeline(StandardScaler(), PLSRegression(n_components=m,
            scale=False, max_iter=1000, tol=1e-10)).fit(features, response)
    raise ValueError(method)

def standardized_slopes(fitted, method):
    if method == "PCR":
        return fitted[1].components_.T @ fitted[-1].coef_
    return fitted[-1].coef_.ravel()

# %% [markdown]
# ## 1. Select M by development-only cross-validation
# M=0 is the training-mean baseline. For M>0, both PCA and supervised PLS
# must be reconstructed within the training fold. No test labels enter here.

# %%
cv_rows, coefficient_rows = [], []
for method in ["PCR", "PLS"]:
    for m in range(p + 1):
        oof, losses = np.empty(len(y_dev)), []
        for train, valid in folds:
            prediction = (np.full(len(valid), y_dev[train].mean()) if m == 0 else
                fit_components(method, m, X_dev[train], y_dev[train]).predict(X_dev[valid]).ravel())
            oof[valid] = prediction
            losses.append(np.mean((y_dev[valid] - prediction)**2))
        if m:
            fitted = fit_components(method, m, X_dev, y_dev)
            beta = standardized_slopes(fitted, method)
            training_mse = np.mean((y_dev - fitted.predict(X_dev).ravel())**2)
        else:
            beta = np.zeros(p)
            training_mse = np.mean((y_dev - y_dev.mean())**2)
        cv_rows.append({"method": method, "components": m,
            "cv_mse": np.mean((y_dev - oof)**2),
            "heuristic_se": np.std(losses, ddof=1) / np.sqrt(len(folds)),
            "training_mse": training_mse})
        coefficient_rows.append({"method": method, "components": m,
            **{f"x{j+1}": beta[j] for j in range(p)}})
cv_table = pd.DataFrame(cv_rows)
coefficient_table = pd.DataFrame(coefficient_rows)
one_se_rows = []
for method in ["PCR", "PLS"]:
    table = cv_table[cv_table.method == method]
    minimum = table.loc[table.cv_mse.idxmin()]
    threshold = minimum.cv_mse + minimum.heuristic_se
    simpler = table[table.cv_mse <= threshold].sort_values("components").iloc[0]
    one_se_rows.append({"method": method, "minimum_m": int(minimum.components),
                       "one_se_m": int(simpler.components), "threshold": threshold})
one_se_table = pd.DataFrame(one_se_rows)
selected = cv_table.sort_values(["cv_mse", "components", "method"]).iloc[0]
selected_method, selected_m = str(selected.method), int(selected.components)
if selected_m:
    final_model = fit_components(selected_method, selected_m, X_dev, y_dev)
    test_prediction = final_model.predict(X_test).ravel()
else:
    final_model = None
    test_prediction = np.full(len(y_test), y_dev.mean())
test_mse = float(np.mean((y_test - test_prediction)**2))
print(cv_table.round(4).to_string(index=False))
print(f"Frozen {selected_method}, M={selected_m}; test MSE={test_mse:.4f}")

# %% [markdown]
# ## 2. Verify the SVD formula for PCR
# Z=U D V' is centered/scaled using development rows. PCR uses V_M as
# loadings and U_M D_M as scores. Full-rank M=p recovers least squares.

# %%
scaler = StandardScaler().fit(X_dev)
Z = scaler.transform(X_dev)
yc = y_dev - y_dev.mean()
u, singular, vt = np.linalg.svd(Z, full_matrices=False)
pca = PCA(svd_solver="full").fit(Z)
variance_table = pd.DataFrame({"component": np.arange(1, p + 1),
    "x_variance_fraction": pca.explained_variance_ratio_,
    "cumulative_x_variance": np.cumsum(pca.explained_variance_ratio_),
    "score_response_correlation": [np.corrcoef((Z @ vt.T)[:, j], yc)[0, 1] for j in range(p)]})
loading_table = pd.DataFrame(vt.T, index=[f"x{j+1}" for j in range(p)],
                             columns=[f"PC{m+1}" for m in range(p)])
for m in range(1, p + 1):
    beta_svd = vt[:m].T @ ((u[:, :m].T @ yc) / singular[:m])
    fitted = fit_components("PCR", m, X_dev, y_dev)
    assert np.allclose(y_dev.mean() + Z @ beta_svd, fitted.predict(X_dev))
ols = LinearRegression().fit(X_dev, y_dev)
full_pcr = fit_components("PCR", p, X_dev, y_dev)
assert np.allclose(full_pcr.predict(X_dev), ols.predict(X_dev))

# %% [markdown]
# ## 3. Reconstruct one-response PLS by deflation
# For already standardized X, w is proportional to E' f. Subsequent steps
# remove score contributions from both E and f. This is one PLS1 algorithm;
# component signs can change without changing predictions.

# %%
def manual_pls(features, response, m):
    x_mean, y_mean = features.mean(axis=0), response.mean()
    E, f = features - x_mean, response - y_mean
    weights, loadings, q_values = [], [], []
    for _ in range(m):
        w = E.T @ f
        w = w / np.linalg.norm(w)
        t = E @ w
        loading = E.T @ t / (t @ t)
        q = float(f @ t / (t @ t))
        weights.append(w); loadings.append(loading); q_values.append(q)
        E = E - np.outer(t, loading)
        f = f - t * q
    W, P = np.column_stack(weights), np.column_stack(loadings)
    beta = W @ np.linalg.solve(P.T @ W, np.array(q_values))
    return beta, float(y_mean - x_mean @ beta), W, P

pls_differences = []
for m in range(1, p + 1):
    beta, intercept, weights, loadings = manual_pls(Z, y_dev, m)
    fitted = PLSRegression(n_components=m, scale=False, max_iter=1000, tol=1e-10).fit(Z, y_dev)
    difference = np.max(np.abs(intercept + Z @ beta - fitted.predict(Z).ravel()))
    pls_differences.append(difference)
    assert difference < 1e-8
first_direction = Z.T @ yc
first_direction /= np.linalg.norm(first_direction)
assert np.isclose(abs(first_direction @ weights[:, 0]), 1)

# %% [markdown]
# ## 4. A low-variance direction can contain the response signal
# In this separate population example, PC1 follows shared variation in x1/x2;
# PC2 follows their difference, which generates y. PCA does not see y. This
# plot uses raw centered inputs (equal units); the main CV pipelines scale.

# %%
example_rng = np.random.default_rng(6423)
z, contrast = example_rng.normal(size=(2, 300))
example_X = np.column_stack([3*z + .7*contrast, 3*z - .7*contrast])
example_y = 3*contrast + .4*example_rng.normal(size=300)
example_pca = PCA(svd_solver="full").fit(example_X)
scores = example_pca.transform(example_X)
example_table = pd.DataFrame({"component": [1, 2],
    "x_variance_fraction": example_pca.explained_variance_ratio_,
    "squared_correlation_with_y": [np.corrcoef(scores[:, j], example_y)[0, 1]**2 for j in range(2)]})
fig, ax = plt.subplots(figsize=(6.5, 5))
points = ax.scatter(*example_X.T, c=example_y, cmap="BrBG", s=16, alpha=.75)
center = example_X.mean(axis=0)
reconstructed = example_pca.inverse_transform(np.column_stack([scores[:16, 0], np.zeros(16)]))
for row, projected in zip(example_X[:16], reconstructed):
    ax.plot([row[0], projected[0]], [row[1], projected[1]], color="#87969b", linewidth=.7)
for j, color in [(0, "#152f38"), (1, "#a85b1a")]:
    arrow = example_pca.components_[j] * np.sqrt(example_pca.explained_variance_[j]) * 2
    ax.arrow(*center, *arrow, color=color, width=.035, length_includes_head=True)
    ax.text(*(center+arrow), f"PC{j+1}")
ax.set(xlabel="x1", ylabel="x2", aspect="equal", title="Large X variance versus predictive direction")
fig.colorbar(points, ax=ax, label="Response y"); fig.tight_layout()
fig.savefig(OUT / "pca-geometry.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg": plt.show()
plt.close(fig)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
pos = np.arange(2)
ax.bar(pos-.18, example_table.x_variance_fraction, .36, color="#6d858e", label="X variance fraction")
ax.bar(pos+.18, example_table.squared_correlation_with_y, .36, color="#00695c", label="Squared correlation with y")
ax.set(xticks=pos, xticklabels=["PC1", "PC2"], ylim=(0, 1.05), ylabel="Fraction")
ax.legend(frameon=False); fig.tight_layout()
fig.savefig(OUT / "pca-response.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg": plt.show()
plt.close(fig)

# %% [markdown]
# ## 5. Inspect component counts and coefficient paths
# Fewer components constrain the original slopes to a lower-dimensional
# span; these are still linear models in the original predictors.

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for method, color in [("PCR", "#a85b1a"), ("PLS", "#00695c")]:
    table = cv_table[cv_table.method == method]
    ax.plot(table.components, table.cv_mse, "o-", label=method+" CV", color=color)
    ax.plot(table.components, table.training_mse, ":", color=color)
ax.set(xlabel="Number of components M", ylabel="MSE", xticks=range(p+1))
ax.legend(frameon=False); fig.tight_layout()
fig.savefig(OUT / "component-cv.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg": plt.show()
plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4), sharey=True)
for ax, method in zip(axes, ["PCR", "PLS"]):
    table = coefficient_table[coefficient_table.method == method]
    for j in range(p): ax.plot(table.components, table[f"x{j+1}"], label=f"x{j+1}")
    ax.set(xlabel="M", title=method, xticks=range(p+1))
axes[0].set_ylabel("Standardized slope"); axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "component-paths.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg": plt.show()
plt.close(fig)
cv_table.to_csv(OUT / "component-cv.csv", index=False)
coefficient_table.to_csv(OUT / "component-coefficients.csv", index=False)
one_se_table.to_csv(OUT / "one-se-rule.csv", index=False)
variance_table.to_csv(OUT / "pca-variance.csv", index=False)
loading_table.to_csv(OUT / "pca-loadings.csv", index_label="predictor")
example_table.to_csv(OUT / "low-variance-signal.csv", index=False)
data = pd.DataFrame(X, columns=[f"x{j+1}" for j in range(p)])
data["y"], data["split"] = y, np.where(np.isin(np.arange(len(y)), dev_id), "development", "test")
data.to_csv(OUT / "observations.csv", index=False)
summary = {"n_development": len(y_dev), "n_test": len(y_test),
    "selected_method": selected_method, "selected_components": selected_m,
    "selected_cv_mse": float(selected.cv_mse), "test_mse": test_mse,
    "full_pcr_ols_max_difference": float(np.max(np.abs(full_pcr.predict(X_dev)-ols.predict(X_dev)))),
    "manual_pls_max_difference": float(max(pls_differences)),
    "example_pc1_x_variance": float(example_table.x_variance_fraction.iloc[0]),
    "example_pc2_response_r2": float(example_table.squared_correlation_with_y.iloc[1])}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
print("Saved to outputs/component-regression/")
