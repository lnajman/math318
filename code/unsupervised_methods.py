# %% [markdown]
# # Activity L · PCA, clustering, and matrix completion
# The observations here are synthetic. Use the three checkpoints to change
# coordinate scale, compare grouping rules, and fill a partially observed matrix.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from scipy.spatial.distance import cdist, pdist

rng = np.random.default_rng(31812)
output = Path("outputs/unsupervised-methods")
output.mkdir(parents=True, exist_ok=True)


def save_figure(fig, name):
    fig.savefig(output / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


# %% [markdown]
# ## A. Compare the two PCA geometries
# The third column is measured on a much larger numerical scale. Compare
# the leading directions before and after dividing by column standard deviations.
# Use the same divisor, n, for variances and covariances.

# %%
base = rng.standard_normal((120, 3))
x = np.column_stack([
    base[:, 0],
    .8*base[:, 0] + .5*base[:, 1],
    12*(.3*base[:, 0] + base[:, 2]),
])
centered = x - x.mean(axis=0)
scale = centered.std(axis=0)
standardized = centered / scale
covariance = centered.T @ centered / len(x)
correlation = covariance / np.outer(scale, scale)
np.testing.assert_allclose(correlation, standardized.T @ standardized / len(x))

pve_rows = []
leading_directions = []
for label, working in [("Covariance", centered), ("Correlation", standardized)]:
    u, singular, vt = np.linalg.svd(working, full_matrices=False)
    scores = working @ vt.T
    spectrum = singular**2 / len(working)
    np.testing.assert_allclose(spectrum, np.linalg.eigvalsh(working.T @ working / len(working))[::-1])
    np.testing.assert_allclose(scores, u*singular, atol=1e-12)
    loadings = vt[0]
    if loadings[np.argmax(np.abs(loadings))] < 0:
        loadings = -loadings
    leading_directions.append(loadings)
    rank_two = scores[:, :2] @ vt[:2]
    np.testing.assert_allclose(np.square(working-rank_two).sum()/len(working), spectrum[2:].sum())
    for component, share in enumerate(spectrum/spectrum.sum(), 1):
        pve_rows.append({"geometry": label, "component": component, "pve": share})

pve = pd.DataFrame(pve_rows)
pve.to_csv(output / "pca-variance.csv", index=False)
print("Leading directions, oriented by the largest loading:")
print(pd.DataFrame(leading_directions, index=["Covariance", "Correlation"]).round(3))
print(pve.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
component = np.arange(1, 4)
for offset, group, color in [(-.17, "Covariance", "#34798b"), (.17, "Correlation", "#bd7146")]:
    ax.bar(component+offset, pve.loc[pve.geometry==group, "pve"], width=.32, label=group, color=color)
ax.set(xlabel="Component", ylabel="Proportion of variance", xticks=component, ylim=(0, 1.08))
ax.legend(frameon=False)
save_figure(fig, "pca-variance")

# %% [markdown]
# ## B. Track K-means and compare hierarchical cuts
# With Euclidean distance, the mean minimizes within-group squared error.
# Track one solution under alternating assignments and means. Repeat using
# distinct random starting centers to check whether the lowest costs agree.

# %%
cluster_x = np.vstack([
    rng.normal(loc=(-2, 1), scale=(.7, .55), size=(60, 2)),
    rng.normal(loc=(.4, -1.0), scale=(.8, .45), size=(48, 2)),
    rng.normal(loc=(1.7, 1.25), scale=(.55, .5), size=(42, 2)),
])


def lloyd(data, centers, max_iterations=100):
    centers = centers.copy()
    history = []
    previous = None
    for _ in range(max_iterations):
        group = cdist(data, centers, metric="sqeuclidean").argmin(axis=1)
        for k in range(len(centers)):
            members = data[group==k]
            if len(members):
                centers[k] = members.mean(axis=0)
        history.append(float(np.square(data-centers[group]).sum()))
        if np.array_equal(group, previous):
            break
        previous = group
    np.testing.assert_array_less(np.diff(history), 1e-9)
    return group, history


initializations = [cluster_x[rng.choice(len(cluster_x), 3, replace=False)] for _ in range(12)]
fits = [lloyd(cluster_x, centers) for centers in initializations]
best_groups, best_trace = min(fits, key=lambda fit: fit[1][-1])
within_pairs = sum(
    2*pdist(cluster_x[best_groups==k], metric="sqeuclidean").sum()/np.sum(best_groups==k)
    for k in np.unique(best_groups)
)
np.testing.assert_allclose(within_pairs, 2*best_trace[-1])
pd.DataFrame({
    "start": np.arange(1, len(fits)+1),
    "iterations": [len(trace) for _, trace in fits],
    "inertia": [trace[-1] for _, trace in fits],
}).to_csv(output / "kmeans-starts.csv", index=False)

small = cluster_x[::6]
complete_tree = linkage(small, method="complete", metric="euclidean")
single_tree = linkage(small, method="single", metric="euclidean")
for tree in [complete_tree, single_tree]:
    for k in [2, 3]:
        assert len(np.unique(cut_tree(tree, n_clusters=k)))==k
inversion = linkage([(0, 0), (2, 0), (1, 1.8)], method="centroid")
np.testing.assert_allclose(inversion[:, 2], [2, 1.8])
print("Best and worst K-means starting costs:", round(best_trace[-1], 3),
      round(max(trace[-1] for _, trace in fits), 3))
print("Centroid linkage inversion:", inversion[:, 2])

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), layout="constrained")
for ax, tree, label in zip(axes, (single_tree, complete_tree), ("Single linkage", "Complete linkage")):
    dendrogram(tree, ax=ax, color_threshold=2.3, above_threshold_color="#314d57", no_labels=True)
    ax.axhline(2.3, linestyle="--", color="#bd7146")
    ax.set(title=label, xlabel="Leaves", ylabel="Merge dissimilarity")
save_figure(fig, "linkage-demo")

# %% [markdown]
# ## C. Fill missing entries and validate rank
# Two disjoint masks hide known entries of a synthetic matrix. Hold back the
# test mask until rank selection is finished. Estimate centers using only the
# available entries, then fit in those fixed centered coordinates.

# %%
latent = rng.normal(size=(110, 2))
loading = rng.normal(size=(9, 2))
truth = latent @ loading.T + np.linspace(-2, 2, 9) + .22*rng.normal(size=(110, 9))
test_mask = np.zeros(truth.shape, dtype=bool)
validation_mask = np.zeros_like(test_mask)
for row in rng.choice(len(truth), 95, replace=False):
    test_col, validation_col = rng.choice(truth.shape[1], 2, replace=False)
    test_mask[row, test_col] = True
    validation_mask[row, validation_col] = True
assert not np.any(test_mask & validation_mask)
training_mask = ~(test_mask | validation_mask)
incomplete = np.where(training_mask, truth, np.nan)


def complete_matrix(incomplete, rank, max_iterations=400, tolerance=1e-7):
    observed = np.isfinite(incomplete)
    means = np.nanmean(incomplete, axis=0)
    centered = incomplete - means
    filled = np.where(observed, centered, 0.0)
    history = []
    for _ in range(max_iterations):
        u, singular, vt = np.linalg.svd(filled, full_matrices=False)
        estimate = (u[:, :rank]*singular[:rank]) @ vt[:rank]
        error = np.square(centered[observed]-estimate[observed]).sum()
        filled[~observed] = estimate[~observed]
        if history and history[-1] - error <= tolerance*max(1, history[-1]):
            history.append(float(error))
            break
        history.append(float(error))
    np.testing.assert_allclose(filled[observed], centered[observed])
    np.testing.assert_array_less(np.diff(history), 1e-8)
    return filled + means, np.array(history)


def rmse(values, predicted):
    return float(np.sqrt(np.mean(np.square(values-predicted))))


rank_rows = []
for rank in range(1, 5):
    completed, history = complete_matrix(incomplete, rank)
    rank_rows.append({"rank": rank, "validation_rmse": rmse(truth[validation_mask], completed[validation_mask]),
                      "last_observed_sse": history[-1], "iterations": len(history)})
validation = pd.DataFrame(rank_rows)
validation.to_csv(output / "completion-validation.csv", index=False)
selected_rank = int(validation.loc[validation.validation_rmse.idxmin(), "rank"])
print(validation.round(5).to_string(index=False))

# %% [markdown]
# ## Evaluate the chosen rank on the test cells
# Restore validation entries for the final fit. Hold the test cells out again.
# Compare predictions on the same test mask to column-mean imputation.

# %%
refit_input = np.where(test_mask, np.nan, truth)
final, history = complete_matrix(refit_input, selected_rank)
observed_final = ~test_mask
np.testing.assert_allclose(final[observed_final], truth[observed_final], atol=1e-12)
test_mean = np.broadcast_to(np.nanmean(refit_input, axis=0), truth.shape)[test_mask]
test_rmse = rmse(truth[test_mask], final[test_mask])
baseline_rmse = rmse(truth[test_mask], test_mean)
summary = {
    "covariance_first_pve": float(pve.query("geometry == 'Covariance' and component == 1").pve.iloc[0]),
    "correlation_first_pve": float(pve.query("geometry == 'Correlation' and component == 1").pve.iloc[0]),
    "best_kmeans_inertia": float(best_trace[-1]),
    "best_kmeans_pairwise_wcv": float(within_pairs),
    "completion_rank": selected_rank,
    "validation_entries": int(validation_mask.sum()),
    "test_entries": int(test_mask.sum()),
    "test_rmse": test_rmse,
    "mean_baseline_rmse": baseline_rmse,
}
(output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
pd.DataFrame({"row":np.where(test_mask)[0], "column":np.where(test_mask)[1],
              "observed_for_evaluation":truth[test_mask], "imputed":final[test_mask]}).to_csv(
                  output / "completion-test.csv",index=False)
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
axes[0].plot(validation["rank"], validation.validation_rmse, marker="o", color="#34798b")
axes[0].set(xlabel="Candidate rank", ylabel="Validation RMSE", xticks=validation["rank"])
limits = [min(truth[test_mask].min(),final[test_mask].min()), max(truth[test_mask].max(),final[test_mask].max())]
axes[1].plot(limits, limits, "--", color="#708088")
axes[1].scatter(truth[test_mask], final[test_mask], color="#34798b", s=13, alpha=.7)
axes[1].set(xlabel="Original test entry", ylabel="Imputed test entry")
save_figure(fig, "completion-validation")
print(json.dumps(summary, indent=2))
