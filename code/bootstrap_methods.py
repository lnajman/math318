# %% [markdown]
# # Bootstrap: uncertainty from resampled observations
# MATH 318 · Chapter 5 · Activity B
#
# Follow the original two-asset allocation example, then bootstrap regression
# coefficients and inspect overlap. All data are new synthetic draws, not the
# original Portfolio or Auto observations. The covariance parameters of the
# first simulation match the slide example so the population target is known.

# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("outputs/bootstrap-methods")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.hashsalt": "math318-bootstrap"})

def allocation(rows):
    covariance = np.cov(rows, rowvar=False, ddof=1)
    denominator = covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1]
    if denominator <= 0:
        raise ValueError("The allocation statistic is undefined for this sample.")
    return (covariance[1, 1] - covariance[0, 1]) / denominator

# %% [markdown]
# ## 1. See repeated sampling when the population is known
# The target minimizes the variance of alpha*A + (1-alpha)*B without imposing
# a 0-to-1 constraint. With variances 1 and 1.25 and covariance 0.5, alpha is
# 0.6. Generate 1,000 independent samples of 100 paired observations. In real
# data analysis we usually cannot obtain those extra independent samples.

# %%
population_covariance = np.array([[1.0, 0.5], [0.5, 1.25]])
alpha_true = 0.6
sampling_rng = np.random.default_rng(5417)
sampling_alpha = np.array([
    allocation(sampling_rng.multivariate_normal([0, 0], population_covariance, size=100))
    for _ in range(1000)
])
sampling_se = float(sampling_alpha.std(ddof=1))

# %% [markdown]
# ## 2. Now bootstrap one observed sample
# Resample row indices, then use the same indices for both asset columns.
# Resampling the columns independently would destroy their observed pairing.
# B controls the Monte Carlo approximation, not the number of original rows.

# %%
observed_rng = np.random.default_rng(5418)
portfolio = observed_rng.multivariate_normal([0, 0], population_covariance, size=100)
alpha_hat = float(allocation(portfolio))
B = 2500
bootstrap_rng = np.random.default_rng(5419)
portfolio_indices = bootstrap_rng.integers(0, len(portfolio), size=(B, len(portfolio)))
bootstrap_alpha = np.array([allocation(portfolio[index]) for index in portfolio_indices])
bootstrap_se = float(bootstrap_alpha.std(ddof=1))
alpha_interval = np.quantile(bootstrap_alpha, [0.05, 0.95])
print(f"True alpha: {alpha_true:.4f} | Observed alpha: {alpha_hat:.4f}")
print(f"Repeated-sampling SE: {sampling_se:.4f} | Bootstrap SE: {bootstrap_se:.4f}")
print("Approximate 90% percentile interval:", np.round(alpha_interval, 4))

# %% [markdown]
# ## 3. Interpret standard error and interval separately
# Bootstrap SE is the sample SD of the B estimates, using denominator B-1.
# Do not divide it by sqrt(B) to estimate the original statistic's SE.
# The 5th and 95th percentiles form a simple approximate 90% interval, not an
# exact-coverage guarantee or a posterior probability statement. Other interval
# methods and dependence structures require additional choices.

# %%
alpha_table = pd.DataFrame({"quantity": ["population_alpha", "observed_alpha", "sampling_se",
    "bootstrap_se", "percentile_90_lower", "percentile_90_upper"],
    "value": [alpha_true, alpha_hat, sampling_se, bootstrap_se, *alpha_interval]})
print(alpha_table.round(5).to_string(index=False))

# %% [markdown]
# ## 4. Bootstrap a regression coefficient by resampling pairs
# Generate a separate independent-observation regression dataset. Each row
# contains predictor and response; resample that pair together. The classical
# least-squares SE below is a reference under this simulated homoscedastic
# linear model. It need not equal a finite-sample pairs-bootstrap SE exactly.

# %%
regression_rng = np.random.default_rng(5420)
reg_x = regression_rng.uniform(-2, 2, 96)
reg_y = 2 + 1.5 * reg_x + regression_rng.normal(0, 0.7, len(reg_x))
reg_design = np.column_stack([np.ones(len(reg_x)), reg_x])

def fit_regression(design, response):
    beta, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("A bootstrap design lost rank; inspect this resample.")
    return beta

beta_hat = fit_regression(reg_design, reg_y)
sigma2_hat = np.sum((reg_y - reg_design @ beta_hat)**2) / (len(reg_y) - reg_design.shape[1])
classical_se = np.sqrt(np.diag(sigma2_hat * np.linalg.inv(reg_design.T @ reg_design)))
regression_indices = np.random.default_rng(5421).integers(0, len(reg_y), size=(B, len(reg_y)))
bootstrap_beta = np.empty((B, 2))
overlap_rows = []
for b, index in enumerate(regression_indices):
    bootstrap_beta[b] = fit_regression(reg_design[index], reg_y[index])
    omitted = np.ones(len(reg_y), dtype=bool)
    omitted[index] = False
    training_mse = np.mean((reg_y[index] - reg_design[index] @ bootstrap_beta[b])**2)
    oob_mse = float(np.mean((reg_y[omitted] - reg_design[omitted] @ bootstrap_beta[b])**2)) if omitted.any() else np.nan
    overlap_rows.append({"resample": b, "unique_rows": len(np.unique(index)),
        "omitted_rows": int(omitted.sum()), "training_mse": training_mse, "oob_mse": oob_mse})
beta_se = bootstrap_beta.std(axis=0, ddof=1)
beta_interval = np.quantile(bootstrap_beta, [0.05, 0.95], axis=0)
regression_table = pd.DataFrame({"coefficient": ["intercept", "slope"], "estimate": beta_hat,
    "classical_se": classical_se, "bootstrap_se": beta_se,
    "percentile_90_lower": beta_interval[0], "percentile_90_upper": beta_interval[1]})
print(regression_table.round(5).to_string(index=False))

# %% [markdown]
# ## 5. Why a bootstrap training score is not a test score
# For a specified original row, P(omitted) = (1 - 1/n)^n, about 0.368.
# Count distinct observations, not the n draw positions. The in-resample loss
# reuses observations from fitting. Omitted observations offer a cleaner
# comparison, but each bootstrap model uses duplicates and fewer distinct rows
# than a full-sample fit. These descriptive OOB losses are not asserted to be
# an unbiased estimate of the final full-sample model's prediction error.

# %%
overlap_table = pd.DataFrame(overlap_rows)
expected_omitted_fraction = (1 - 1 / len(reg_y)) ** len(reg_y)
observed_omitted_fraction = float(overlap_table.omitted_rows.mean() / len(reg_y))
print(f"Expected omitted fraction: {expected_omitted_fraction:.4f}")
print(f"Observed omitted fraction: {observed_omitted_fraction:.4f}")
print("Mean resample-training MSE:", overlap_table.training_mse.mean())
print("Mean OOB MSE:", overlap_table.oob_mse.mean())
print("Resamples without omitted observations:", int(overlap_table.oob_mse.isna().sum()))

# %% [markdown]
# ## 6. Inspect the sampling distributions
# The bootstrap distribution is conditional on one observed sample; the
# repeated-sampling distribution uses the known simulation population. Their
# centers and spreads need not coincide. The second panel concerns uncertainty
# of a regression coefficient, rather than prediction loss for a new response.

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.hist(sampling_alpha, bins=30, density=True, alpha=0.45, color="#6d858e", label="New population samples")
ax.hist(bootstrap_alpha, bins=30, density=True, histtype="step", linewidth=2,
             color="#00695c", label="Bootstrap of one sample")
ax.axvline(alpha_true, color="#a85b1a", linestyle="--", label="Population alpha")
ax.set(xlabel="Allocation statistic", ylabel="Density")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "bootstrap-allocation.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg":
    plt.show()
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.hist(bootstrap_beta[:, 1], bins=35, color="#a8c9b8", edgecolor="white")
ax.axvline(beta_hat[1], color="#00695c", label="Observed slope")
for endpoint in beta_interval[:, 1]:
    ax.axvline(endpoint, color="#a85b1a", linestyle="--")
ax.set(xlabel="Bootstrap regression slope", ylabel="Resamples")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "bootstrap-regression.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg":
    plt.show()
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.hist(overlap_table.omitted_rows, bins=np.arange(15.5, 53.5), color="#a8c9b8", edgecolor="white")
ax.axvline(len(reg_y) * expected_omitted_fraction, color="#a85b1a", linestyle="--", label="Expected count")
ax.set(xlabel="Original rows omitted from a bootstrap resample of 96 draws", ylabel="Resamples")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "bootstrap-overlap.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg":
    plt.show()
plt.close(fig)

# %% [markdown]
# ## 7. Save evidence and state the sampling unit
# Describe what was resampled, which uncertainty was estimated, and why the
# bootstrap repetitions are not additional independent observations. Explain
# what would have to change for repeated measurements or time-dependent data.

# %%
pd.DataFrame(portfolio, columns=["asset_a", "asset_b"]).to_csv(OUT / "portfolio-observations.csv", index=False)
pd.DataFrame({"alpha": bootstrap_alpha}).to_csv(OUT / "bootstrap-alpha.csv", index=False)
pd.DataFrame({"alpha": sampling_alpha}).to_csv(OUT / "sampling-alpha.csv", index=False)
pd.DataFrame({"draw_position": np.arange(1, 101), "source_row": portfolio_indices[0]}).to_csv(OUT / "one-resample.csv", index=False)
pd.DataFrame({"x": reg_x, "y": reg_y}).to_csv(OUT / "regression-observations.csv", index=False)
pd.DataFrame(bootstrap_beta, columns=["intercept", "slope"]).to_csv(OUT / "bootstrap-coefficients.csv", index=False)
alpha_table.to_csv(OUT / "allocation-summary.csv", index=False)
regression_table.to_csv(OUT / "regression-summary.csv", index=False)
overlap_table.to_csv(OUT / "bootstrap-overlap.csv", index=False)
summary = {"bootstrap_repetitions": B, "portfolio_rows": len(portfolio), "regression_rows": len(reg_y),
    "alpha_true": alpha_true, "alpha_hat": alpha_hat, "sampling_se": sampling_se,
    "bootstrap_se": bootstrap_se, "alpha_90_lower": float(alpha_interval[0]),
    "alpha_90_upper": float(alpha_interval[1]), "expected_omitted_fraction": expected_omitted_fraction,
    "observed_omitted_fraction": observed_omitted_fraction,
    "training_mse_mean": float(overlap_table.training_mse.mean()),
    "oob_mse_mean": float(overlap_table.oob_mse.mean())}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Saved to outputs/bootstrap-methods/")

