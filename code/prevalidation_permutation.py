# %% [markdown]
# # Pre-validation and permutation: specify the question
# MATH 318 · Chapter 5 · Activity C
#
# Start with a two-group permutation test, then construct an adaptive
# out-of-fold predictor. The final extension calibrates a global association
# statistic by rerunning its complete pipeline. It does NOT test incremental
# value conditional on clinical covariates. All datasets are synthetic.

# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("outputs/prevalidation-permutation")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.hashsalt": "math318-permutation"})

def absolute_mean_difference(a, b):
    return float(abs(np.mean(b) - np.mean(a)))

def monte_carlo_pvalue(observed, null_statistics):
    values = np.asarray(null_statistics)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Supply a nonempty finite vector of permutation statistics.")
    exceedances = int(np.count_nonzero(values >= observed - 1e-12))
    return exceedances, (exceedances + 1) / (len(values) + 1)

# %% [markdown]
# ## 1. A null distribution from group-label permutations
# Two independent groups each contain 24 observations. Under the null of a
# common distribution, group labels are exchangeable. The statistic is the
# ABSOLUTE difference in sample means. Using that absolute statistic and its
# upper tail defines this two-sided test; do not double its tail probability.

# %%
group_rng = np.random.default_rng(5518)
group_a = group_rng.normal(0, 1, 24)
group_b = group_rng.normal(0.65, 1, 24)
pooled = np.concatenate([group_a, group_b])
observed_difference = absolute_mean_difference(group_a, group_b)
permutation_rng = np.random.default_rng(5519)
B_GROUP = 4999
group_null = np.empty(B_GROUP)
for b in range(B_GROUP):
    shuffled = permutation_rng.permutation(pooled)
    group_null[b] = absolute_mean_difference(shuffled[:24], shuffled[24:])
group_exceedances, group_pvalue = monte_carlo_pvalue(observed_difference, group_null)
print(f"Absolute mean difference: {observed_difference:.4f}")
print(f"Monte Carlo permutation p-value: {group_pvalue:.4f} ({B_GROUP} permutations)")

# %% [markdown]
# ## 2. Construct an adaptive predictor without its own held-out labels
# This separate synthetic example has 78 rows and 200 candidate predictors.
# In each of six folds, standardize, select 12 predictors, and fit ridge on
# training rows only. Collect one score per omitted row. The settings are fixed
# in advance; if they were tuned, tuning would also belong inside that fold.

# %%
score_rng = np.random.default_rng(5520)
score_X = score_rng.normal(size=(78, 200))
score_y = 1.1 * score_X[:, 0] - 0.8 * score_X[:, 1] + score_rng.normal(0, 0.9, 78)
score_folds = list(KFold(6, shuffle=True, random_state=25).split(score_X))
score_pipeline = make_pipeline(StandardScaler(),
    SelectKBest(score_func=f_regression, k=12), Ridge(alpha=8))

def prevalidated_scores(features, response, folds):
    scores = np.full(len(response), np.nan)
    counts = np.zeros(len(response), dtype=int)
    for train, valid in folds:
        assert not (set(train) & set(valid))
        fitted = clone(score_pipeline).fit(features[train], response[train])
        scores[valid] = fitted.predict(features[valid])
        counts[valid] += 1
    assert np.all(counts == 1) and np.isfinite(scores).all()
    return scores

oof_score = prevalidated_scores(score_X, score_y, score_folds)
reused_score = clone(score_pipeline).fit(score_X, score_y).predict(score_X)
oof_mse = float(np.mean((score_y - oof_score)**2))
reused_mse = float(np.mean((score_y - reused_score)**2))
print(f"Reused-data MSE: {reused_mse:.4f} | Out-of-fold MSE: {oof_mse:.4f}")

# %% [markdown]
# ## 3. Distinguish construction from inference
# Each row's label was omitted from the fit that generated its score. This
# removes direct reuse for that score, but scores across rows are dependent
# through overlapping training data. Plugging the scores into a second-stage
# regression does not automatically give correctly calibrated ordinary p-values.
# The original clinical-predictor comparison motivates this construction; the
# present numerical example contains no clinical adjustment or clinical claim.

# %% [markdown]
# ## 4. Extension: permute the whole adaptive procedure
# Null: responses are independent of the complete feature matrix and are
# exchangeable across these independent rows. Statistic: absolute correlation
# of response with its prevalidated score. Hold the response-independent folds
# fixed and recompute scaling, selection, fitting, and scores for every shuffle.
# B=199 gives coarse Monte Carlo resolution of 1/200. This tests GLOBAL signal,
# not added value after adjusting for covariates, and not final prediction error.

# %%
def association_statistic(features, response, folds):
    scores = prevalidated_scores(features, response, folds)
    return float(abs(np.corrcoef(response, scores)[0, 1]))

observed_association = float(abs(np.corrcoef(score_y, oof_score)[0, 1]))
B_PIPELINE = 199
pipeline_rng = np.random.default_rng(5521)
pipeline_null = np.empty(B_PIPELINE)
for b in range(B_PIPELINE):
    permuted_y = pipeline_rng.permutation(score_y)
    pipeline_null[b] = association_statistic(score_X, permuted_y, score_folds)
pipeline_exceedances, pipeline_pvalue = monte_carlo_pvalue(observed_association, pipeline_null)
print(f"Absolute out-of-fold association: {observed_association:.4f}")
print(f"Global-null pipeline permutation p-value: {pipeline_pvalue:.4f}")

# %% [markdown]
# ## 5. Inspect what each null distribution represents
# Neither histogram is a bootstrap sampling distribution. The first shuffles
# group assignment under a common-distribution null. The second reruns adaptive
# prediction under an X-response independence null. The latter cannot answer
# whether a predictor adds information beyond a clinical variable that already
# predicts y. Such a test needs its own null, assumptions, and calibration.

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.hist(group_null, bins=35, color="#a8c9b8", edgecolor="white")
ax.axvline(observed_difference, color="#a85b1a", linewidth=2, label="Observed")
ax.set(xlabel="Absolute group mean difference", ylabel="Permutations")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "group-permutation.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg":
    plt.show()
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.hist(pipeline_null, bins=25, color="#b4c6d0", edgecolor="white")
ax.axvline(observed_association, color="#a85b1a", linewidth=2, label="Observed")
ax.set(xlabel="Absolute out-of-fold correlation", ylabel="Permutations")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "pipeline-permutation.svg", metadata={"Date": None})
if plt.get_backend().lower() != "agg":
    plt.show()
plt.close(fig)

# %% [markdown]
# ## 6. Save the audit trail
# State the null, the exchangeable unit, the statistic, and which operations
# were recomputed. Explain why a Monte Carlo result is not reported as p=0 and
# why a generic response permutation would be inappropriate for every
# conditional null or a dependent time series.

# %%
pd.DataFrame({"group": ["a"] * 24 + ["b"] * 24, "response": pooled}).to_csv(OUT / "group-observations.csv", index=False)
pd.DataFrame({"statistic": group_null}).to_csv(OUT / "group-permutation-null.csv", index=False)
pd.DataFrame({"observed_y": score_y, "reused_score": reused_score, "prevalidated_score": oof_score}).to_csv(OUT / "prevalidated-scores.csv", index=False)
pd.DataFrame({"statistic": pipeline_null}).to_csv(OUT / "pipeline-permutation-null.csv", index=False)
summary = {"group_permutations": B_GROUP, "group_statistic": observed_difference,
    "group_exceedances": group_exceedances, "group_pvalue": group_pvalue,
    "score_rows": len(score_y), "score_predictors": score_X.shape[1], "score_folds": len(score_folds),
    "reused_mse": reused_mse, "oof_mse": oof_mse,
    "pipeline_permutations": B_PIPELINE, "pipeline_statistic": observed_association,
    "pipeline_exceedances": pipeline_exceedances, "pipeline_pvalue": pipeline_pvalue}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Saved to outputs/prevalidation-permutation/")

