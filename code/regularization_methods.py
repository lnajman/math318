# %% [markdown]
# # Ridge and lasso: objectives, paths, tuning, and risk
# MATH 318 · Chapter 6 · Activity E
#
# This independent synthetic dataset is separate from Activity D. Lambda here
# always multiplies the penalty in RSS + lambda*penalty. Ridge.alpha=lambda;
# Lasso.alpha=lambda/(2*n_training). Each fold fits its own standardization.

# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from sklearn.linear_model import Ridge, Lasso, LinearRegression, lasso_path
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("outputs/regularization-methods")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.hashsalt": "math318-penalties"})
rng = np.random.default_rng(6420)
common = rng.normal(size=160)
X = np.column_stack([common + .25 * rng.normal(size=160),
                     common + .25 * rng.normal(size=160), rng.normal(size=(160, 5))])
y = 1 + 1.5 * X[:, 0] + X[:, 1] + .8 * X[:, 2] - .5 * X[:, 3] + rng.normal(0, 1, 160)
dev_id, test_id = train_test_split(np.arange(len(y)), test_size=40, random_state=20)
X_dev, y_dev = X[dev_id], y[dev_id]
X_test, y_test = X[test_id], y[test_id]
lambdas = np.logspace(-2, 4, 49)
folds = list(KFold(5, shuffle=True, random_state=28).split(X_dev))

def fit_penalty(method, lam, features, response):
    if lam == 0:
        model = LinearRegression()
    elif method == "Ridge":
        model = Ridge(alpha=lam, solver="svd")
    elif method == "Lasso":
        model = Lasso(alpha=lam / (2 * len(response)), tol=1e-9, max_iter=50000)
    else:
        raise ValueError(method)
    return make_pipeline(StandardScaler(), model).fit(features, response)

# %% [markdown]
# ## 1. Compare development-fold errors, not just fitted coefficients
# Lambda is fixed while the whole pipeline is refitted in each training fold.
# Mean fold R-squared is also saved: it weights fold-specific denominators and
# need not choose the same setting as pooled MSE. MSE is our prespecified rule.

# %%
cv_rows, fitted_paths, coefficient_rows = [], {}, []
for method in ["Ridge", "Lasso"]:
    fitted_paths[method] = []
    for lam in lambdas:
        oof = np.empty(len(y_dev))
        losses, r2_scores = [], []
        for train, valid in folds:
            fitted = fit_penalty(method, lam, X_dev[train], y_dev[train])
            predicted = fitted.predict(X_dev[valid])
            oof[valid] = predicted
            losses.append(np.mean((y_dev[valid] - predicted)**2))
            r2_scores.append(1 - np.sum((y_dev[valid] - predicted)**2) /
                             np.sum((y_dev[valid] - y_dev[valid].mean())**2))
        full = fit_penalty(method, lam, X_dev, y_dev)
        fitted_paths[method].append(full)
        coef = full[-1].coef_
        coefficient_rows.append({"method": method, "lambda_math": lam,
            **{f"x{j + 1}": value for j, value in enumerate(coef)}})
        cv_rows.append({"method": method, "lambda_math": lam,
            "software_alpha_full_fit": lam if method == "Ridge" else lam / (2 * len(y_dev)),
            "cv_mse": np.mean((y_dev - oof)**2),
            "heuristic_se": np.std(losses, ddof=1) / np.sqrt(len(folds)),
            "mean_fold_r2": np.mean(r2_scores),
            "training_mse": np.mean((y_dev - full.predict(X_dev))**2),
            "active_at_1e_8": int(np.count_nonzero(np.abs(coef) > 1e-8)),
            "l1_norm": np.linalg.norm(coef, ord=1), "l2_norm": np.linalg.norm(coef)})
cv_table = pd.DataFrame(cv_rows)
coefficient_table = pd.DataFrame(coefficient_rows)
chosen = cv_table.sort_values(["cv_mse", "lambda_math", "method"]).iloc[0]
selected_method, selected_lambda = str(chosen.method), float(chosen.lambda_math)
print(cv_table.loc[cv_table.groupby("method").cv_mse.idxmin()].round(5).to_string(index=False))

# %% [markdown]
# ## 2. Freeze the choice and translate coefficients back to original units
# Slopes in a standardized feature space differ from slopes on the original
# measurement scale. The intercept changes too. Verify prediction equivalence
# on development rows before opening the reserved test responses.

# %%
final_model = fit_penalty(selected_method, selected_lambda, X_dev, y_dev)
scaler, estimator = final_model[0], final_model[-1]
original_coef = estimator.coef_ / scaler.scale_
original_intercept = float(estimator.intercept_ - scaler.mean_ @ original_coef)
assert np.allclose(final_model.predict(X_dev), original_intercept + X_dev @ original_coef)
test_mse = float(np.mean((y_test - final_model.predict(X_test))**2))
print(f"Frozen {selected_method}, lambda={selected_lambda:.5g}; test MSE={test_mse:.4f}")

# %% [markdown]
# ## 3. Paths indexed by lambda and by relative coefficient norm
# All displayed paths use development fits only. The ratio uses the same
# standardized coordinates as the OLS reference. Individual correlated-feature
# coefficients need not shrink monotonically even when the aggregate norm does.

# %%
ols = fit_penalty("Ridge", 0, X_dev, y_dev)
for method, order in [("Ridge", 2), ("Lasso", 1)]:
    table = coefficient_table[coefficient_table.method == method]
    coefs = table[[f"x{j + 1}" for j in range(X.shape[1])]].to_numpy()
    ratio = np.linalg.norm(coefs, ord=order, axis=1) / np.linalg.norm(ols[-1].coef_, ord=order)
    for axis_name, abscissa, label in [("lambda", lambdas, "Lambda in RSS + lambda * penalty"),
                                     ("norm", ratio, f"Relative L{order} coefficient norm")]:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for j in range(X.shape[1]): ax.plot(abscissa, coefs[:, j], label=f"x{j + 1}")
        if axis_name == "lambda": ax.set_xscale("log")
        else: ax.set_xlim(0, 1.03)
        ax.set(xlabel=label, ylabel="Standardized slope", title=method)
        ax.legend(frameon=False, fontsize=8, ncol=4); fig.tight_layout()
        fig.savefig(OUT / f"{method.lower()}-path-{axis_name}.svg", metadata={"Date": None})
        if plt.get_backend().lower() != "agg": plt.show()
        plt.close(fig)
    table = cv_table[cv_table.method == method]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(table.lambda_math, table.cv_mse, color="#00695c")
    local_min = table.loc[table.cv_mse.idxmin()]
    ax.axvline(local_min.lambda_math, color="#a85b1a", linestyle="--", label="Minimum CV")
    ax.set(xscale="log", xlabel="Lambda in RSS + lambda * penalty", ylabel="CV MSE", title=method)
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(OUT / f"{method.lower()}-cv.svg", metadata={"Date": None})
    if plt.get_backend().lower() != "agg": plt.show()
    plt.close(fig)
    if method == "Lasso":
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        norm_ratio = table.l1_norm / np.linalg.norm(ols[-1].coef_, ord=1)
        chosen_ratio = float(table.loc[table.cv_mse.idxmin(), "l1_norm"] / np.linalg.norm(ols[-1].coef_, ord=1))
        ax.plot(norm_ratio, table.cv_mse, color="#00695c")
        ax.axvline(chosen_ratio, color="#a85b1a", linestyle="--", label="Minimum CV")
        ax.set(xlabel="Relative L1 coefficient norm", ylabel="CV MSE", title="Lasso")
        ax.legend(frameon=False); fig.tight_layout()
        fig.savefig(OUT / "lasso-cv-norm.svg", metadata={"Date": None})
        if plt.get_backend().lower() != "agg": plt.show()
        plt.close(fig)

# %% [markdown]
# ## 4. Inspect the constraint geometry
# This separate two-coefficient quadratic loss has the marked OLS center.
# The unit L2 ball is smooth; the unit L1 ball has axis-aligned corners.
# Its lasso contact below has coefficient 2 exactly zero, verified by KKT later.

# %%
geometry_a = np.array([[1., .35], [.35, 1.]])
geometry_ols = np.array([2., .65])
def geometry_ridge(lam):
    return np.linalg.solve(geometry_a + lam * np.eye(2), geometry_a @ geometry_ols)
geometry_lambda = brentq(lambda lam: np.linalg.norm(geometry_ridge(lam)) - 1, 0, 100)
geometry_ridge_point = geometry_ridge(geometry_lambda)
geometry_lasso_point = np.array([1., 0.])
grid_x, grid_y = np.meshgrid(np.linspace(-.6, 2.5, 240), np.linspace(-1.2, 1.8, 240))
delta = np.stack([grid_x - geometry_ols[0], grid_y - geometry_ols[1]], axis=-1)
loss = np.einsum("...i,ij,...j->...", delta, geometry_a, delta)
for method, contact in [("Ridge", geometry_ridge_point), ("Lasso", geometry_lasso_point)]:
    fig, ax = plt.subplots(figsize=(6.2, 4.7))
    level = float((contact - geometry_ols) @ geometry_a @ (contact - geometry_ols))
    ax.contour(grid_x, grid_y, loss, levels=[level, level + .6, level + 1.4], colors="#a85b1a")
    if method == "Ridge":
        angle = np.linspace(0, 2 * np.pi, 300)
        ax.fill(np.cos(angle), np.sin(angle), color="#a8c9b8", alpha=.65)
    else:
        ax.fill([1, 0, -1, 0], [0, 1, 0, -1], color="#a8c9b8", alpha=.65)
    ax.scatter(*geometry_ols, marker="x", color="#a85b1a", label="OLS")
    ax.scatter(*contact, marker="*", s=130, color="#00695c", label="Constrained solution")
    ax.axhline(0, color="#9aabad", linewidth=.6); ax.axvline(0, color="#9aabad", linewidth=.6)
    ax.set(xlabel="Coefficient 1", ylabel="Coefficient 2", title=f"{method}: quadratic loss and unit constraint", aspect="equal")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(OUT / f"{method.lower()}-geometry.svg", metadata={"Date": None})
    if plt.get_backend().lower() != "agg": plt.show()
    plt.close(fig)

# %% [markdown]
# ## 5. Known-population simulation: dense and sparse signals
# This is an oracle teaching experiment, NOT another inspection of the main
# reserved test set. Fix a 50-by-45 design, generate 60 new response vectors,
# and predict at fixed new inputs whose noiseless responses are known.
# Dense and sparse coefficients have the same L2 norm. We estimate conditional
# squared bias and variance over response draws and add known noise variance 1.
# This measures response-sampling variability at this fixed design, not all
# random-design variation. It does not prove a universal method ranking.

# %%
risk_rng = np.random.default_rng(6421)
risk_X = risk_rng.normal(size=(50, 45))
risk_new_X = risk_rng.normal(size=(180, 45))
risk_scaler = StandardScaler().fit(risk_X)
Z, Z0 = risk_scaler.transform(risk_X), risk_scaler.transform(risk_new_X)
u, singular, vt = np.linalg.svd(Z, full_matrices=False)
risk_lambdas = np.logspace(3, -1, 13)
REPETITIONS = 60
risk_rows, pcr_rows = [], []
risk_predictions, risk_truth, response_draws = {}, {}, {}

def record_risk(predictions, truth):
    bias2 = float(np.mean((predictions.mean(axis=0) - truth)**2))
    variance = float(np.mean(predictions.var(axis=0, ddof=0)))
    empirical = float(np.mean((predictions - truth[None, :])**2))
    assert np.isclose(empirical, bias2 + variance)
    return {"squared_bias": bias2, "variance": variance, "simulation_mse": empirical + 1}

for scenario in ["dense", "sparse"]:
    truth_beta = np.full(45, 3 / np.sqrt(45)) if scenario == "dense" else np.r_[3 / np.sqrt(2), 3 / np.sqrt(2), np.zeros(43)]
    f_train, f_new = risk_X @ truth_beta, risk_new_X @ truth_beta
    draws = f_train[:, None] + risk_rng.normal(size=(50, REPETITIONS))
    centers = draws.mean(axis=0)
    yc = draws - centers[None, :]
    response_draws[scenario], risk_truth[scenario] = draws, f_new
    projected = u.T @ yc
    risk_ols_beta = vt.T @ (projected / singular[:, None])
    relative_norms = {method: np.empty((REPETITIONS, len(risk_lambdas))) for method in ["Ridge", "Lasso"]}
    ridge_predictions = np.empty((REPETITIONS, len(risk_lambdas), len(f_new)))
    lasso_predictions = np.empty_like(ridge_predictions)
    training_r2 = {"Ridge": np.empty((REPETITIONS, len(risk_lambdas))), "Lasso": np.empty((REPETITIONS, len(risk_lambdas)))}
    for ell, lam in enumerate(risk_lambdas):
        beta = (vt.T * (singular / (singular**2 + lam))) @ projected
        relative_norms["Ridge"][:, ell] = np.linalg.norm(beta, axis=0) / np.linalg.norm(risk_ols_beta, axis=0)
        ridge_predictions[:, ell] = (Z0 @ beta + centers).T
        training_r2["Ridge"][:, ell] = 1 - np.sum((yc - Z @ beta)**2, axis=0) / np.sum(yc**2, axis=0)
    for r in range(REPETITIONS):
        alphas, coefficients, gaps = lasso_path(Z, yc[:, r], alphas=risk_lambdas / (2 * len(Z)),
                                               tol=1e-10, max_iter=100000)
        assert np.allclose(alphas, risk_lambdas / (2 * len(Z)))
        lasso_predictions[r] = (Z0 @ coefficients + centers[r]).T
        relative_norms["Lasso"][r] = np.linalg.norm(coefficients, ord=1, axis=0) / np.linalg.norm(risk_ols_beta[:, r], ord=1)
        training_r2["Lasso"][r] = 1 - np.sum((yc[:, r, None] - Z @ coefficients)**2, axis=0) / np.sum(yc[:, r]**2)
    risk_predictions[scenario] = {"Ridge": ridge_predictions, "Lasso": lasso_predictions}
    for method, predictions in risk_predictions[scenario].items():
        for ell, lam in enumerate(risk_lambdas):
            risk_rows.append({"scenario": scenario, "method": method, "lambda_math": lam,
                "mean_training_r2": training_r2[method][:, ell].mean(),
                "mean_relative_norm": relative_norms[method][:, ell].mean(),
                **record_risk(predictions[:, ell], f_new)})
    for m in range(46):
        beta = (vt[:m].T / singular[:m]) @ projected[:m] if m else np.zeros((45, REPETITIONS))
        predictions = (Z0 @ beta + centers).T
        pcr_rows.append({"scenario": scenario, "components": m, **record_risk(predictions, f_new)})
risk_table, pcr_risk_table = pd.DataFrame(risk_rows), pd.DataFrame(pcr_rows)
print(risk_table.loc[risk_table.groupby(["scenario", "method"]).simulation_mse.idxmin()].round(4).to_string(index=False))

# %% [markdown]
# ## 6. Read risk curves without using them as data-analysis tuning rules
# The known noiseless truth permits the decomposition in this simulation only.
# The horizontal line is irreducible noise. Comparison against training R2
# follows the slide plots' common index; equal training fit does not force equal
# prediction risk. PCR truncation curves connect to the dimension-reduction block.

# %%
for scenario in ["dense", "sparse"]:
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.8))
    for ax, method in zip(axes, ["Ridge", "Lasso"]):
        table = risk_table[(risk_table.scenario == scenario) & (risk_table.method == method)]
        for column, label, color in [("squared_bias", "Squared bias", "#18313a"), ("variance", "Variance", "#00695c"), ("simulation_mse", "Response MSE", "#a85b1a")]:
            ax.plot(table.lambda_math, table[column], label=label, color=color)
        ax.axhline(1, linestyle=":", color="#6d858e", label="Noise variance")
        ax.set(xscale="log", xlabel="Lambda", ylabel="Conditional simulation risk", title=f"{scenario.title()} signal: {method}")
        ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / f"{scenario}-bias-variance.svg", metadata={"Date": None})
    if plt.get_backend().lower() != "agg": plt.show()
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for method, style in [("Ridge", "--"), ("Lasso", "-")]:
        table = risk_table[(risk_table.scenario == scenario) & (risk_table.method == method)]
        for column, label, color in [("squared_bias", "bias squared", "#18313a"), ("variance", "variance", "#00695c"), ("simulation_mse", "MSE", "#a85b1a")]:
            ax.plot(table.mean_training_r2, table[column], linestyle=style, label=method+": "+label, color=color)
    ax.axhline(1, linestyle=":", color="#6d858e")
    ax.set(xlabel="Mean training R-squared", ylabel="Response simulation MSE", title=f"{scenario.title()} signal")
    ax.legend(frameon=False, fontsize=8, ncol=2); fig.tight_layout()
    fig.savefig(OUT / f"{scenario}-ridge-lasso.svg", metadata={"Date": None})
    if plt.get_backend().lower() != "agg": plt.show()
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    table = risk_table[(risk_table.scenario == scenario) & (risk_table.method == "Ridge")]
    for column, label, color in [("squared_bias", "Squared bias", "#18313a"), ("variance", "Variance", "#00695c"), ("simulation_mse", "Response MSE", "#a85b1a")]:
        ax.plot(table.mean_relative_norm, table[column], color=color, label=label)
    ax.axhline(1, linestyle=":", color="#6d858e", label="Noise variance")
    ax.set(xlabel="Mean relative L2 coefficient norm", ylabel="Conditional simulation risk", title=f"{scenario.title()} signal: ridge")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(OUT / f"{scenario}-ridge-risk-norm.svg", metadata={"Date": None})
    if plt.get_backend().lower() != "agg": plt.show()
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    table = pcr_risk_table[pcr_risk_table.scenario == scenario]
    for column, label, color in [("squared_bias", "Squared bias", "#18313a"), ("variance", "Variance", "#00695c"), ("simulation_mse", "Response MSE", "#a85b1a")]:
        ax.plot(table.components, table[column], label=label, color=color)
    ax.axhline(1, linestyle=":", color="#6d858e")
    ax.set(xlabel="PCR components M", ylabel="Conditional simulation risk", title=f"{scenario.title()} signal: PCR")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(OUT / f"{scenario}-pcr-risk.svg", metadata={"Date": None})
    if plt.get_backend().lower() != "agg": plt.show()
    plt.close(fig)

# %% [markdown]
# ## 7. Save the evidence
# Keep the software normalization, response-sampling assumptions, and the
# distinction between oracle simulation and reserved-test evidence explicit.

# %%
cv_table.to_csv(OUT / "penalty-cv.csv", index=False)
coefficient_table.to_csv(OUT / "coefficient-paths.csv", index=False)
risk_table.to_csv(OUT / "bias-variance.csv", index=False)
pcr_risk_table.to_csv(OUT / "pcr-bias-variance.csv", index=False)
pd.DataFrame({"feature": [f"x{j+1}" for j in range(X.shape[1])],
    "standardized_coefficient": estimator.coef_, "original_coefficient": original_coef}).to_csv(OUT / "selected-coefficients.csv", index=False)
data = pd.DataFrame(X, columns=[f"x{j+1}" for j in range(X.shape[1])]); data["y"] = y
data["split"] = np.where(np.isin(np.arange(len(y)), dev_id), "development", "test")
data.to_csv(OUT / "observations.csv", index=False)
summary = {"n_development": len(y_dev), "n_test": len(y_test), "selected_method": selected_method,
    "selected_lambda": selected_lambda, "selected_cv_mse": float(chosen.cv_mse), "test_mse": test_mse,
    "selected_active_slopes": int(chosen.active_at_1e_8), "original_intercept": original_intercept,
    "risk_repetitions": REPETITIONS, "risk_training_rows": 50, "risk_predictors": 45}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Saved to outputs/regularization-methods/")

