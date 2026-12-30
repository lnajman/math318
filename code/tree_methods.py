# %% [markdown]
# # Activity J · Tree fitting, ensembles, and Bayesian tree updates
#
# Use synthetic observations to compare a pruned tree, bagged trees, a random
# forest, and gradient boosting. Then calculate posterior draws in a small
# model that restricts each Bayesian tree to a root or a one-split stump.
# The original Chapter 8 cases and BART workflow appear in the companion.
# %%
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import confusion_matrix, mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree

out = Path("outputs/tree-methods")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(31808)
X = rng.uniform(-1, 1, size=(480, 6))
mean_response = 2 * (X[:, 0] > 0) + 1.3 * ((X[:, 0] > 0) & (X[:, 1] > .25)) - X[:, 2]
y = mean_response + rng.normal(0, .6, len(X))
features = [f"x{j + 1}" for j in range(X.shape[1])]
pd.DataFrame(X, columns=features).assign(y=y).to_csv(out / "observations.csv", index=False)
dev, test = train_test_split(np.arange(len(y)), test_size=.25, random_state=318)
Xdev, ydev = X[dev], y[dev]
Xtest, ytest = X[test], y[test]
# %% [markdown]
# ## Select a pruning penalty on development data
# Define a fixed penalty grid on the scale of mean leaf impurity. Each fold
# grows and prunes a separate tree. Keep the reserved labels for assessing the
# chosen fit. The development pruning path is useful for inspecting possible
# leaf counts after choosing a setting.
# %%
alphas = [0, .0005, .001, .002, .004, .008, .016, .032, .064]
reg = DecisionTreeRegressor(random_state=318, min_samples_leaf=3)
cv = KFold(n_splits=5, shuffle=True, random_state=318)
tree = GridSearchCV(reg, {"ccp_alpha": alphas}, cv=cv, scoring="neg_mean_squared_error")
tree.fit(Xdev, ydev)
path = reg.cost_complexity_pruning_path(Xdev, ydev)
print(f"Chosen alpha = {tree.best_params_['ccp_alpha']:.4f}; leaves = {tree.best_estimator_.tree_.n_leaves}")
print(f"Development path has {len(path.ccp_alphas)} entries.")
print(export_text(tree.best_estimator_, feature_names=features, max_depth=3))
pruning = pd.DataFrame({"alpha": alphas, "CV MSE": -tree.cv_results_["mean_test_score"]})
pruning.to_csv(out / "pruning.csv", index=False)

# Recoding mirrors the original Carseats exercise. Keep y out of the predictors.
label = (y > 1.5).astype(int)
clf_dev, clf_test = train_test_split(
    np.arange(len(y)), test_size=.25, stratify=label, random_state=319
)
classifier = GridSearchCV(
    DecisionTreeClassifier(random_state=318, criterion="entropy", min_samples_leaf=4),
    {"ccp_alpha": alphas},
    scoring="accuracy",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=318),
)
classifier.fit(X[clf_dev], label[clf_dev])
confusion = confusion_matrix(label[clf_test], classifier.predict(X[clf_test]))
print("Classification confusion matrix (rows actual, columns predicted):\n", confusion)
pd.DataFrame(confusion).to_csv(out / "confusion.csv", index=False)
# %% [markdown]
# ## Average trees and reconstruct the OOB predictions
# Bagging considers all six predictors per split. The forest uses two.
# Both ensembles use bootstrap draws of the development rows. To obtain an OOB
# prediction, average only the trees that omitted that row from their draw.
# %%
bag = RandomForestRegressor(n_estimators=150, max_features=6, oob_score=True, random_state=318)
forest = RandomForestRegressor(n_estimators=150, max_features=2, oob_score=True, random_state=318)
bag.fit(Xdev, ydev)
forest.fit(Xdev, ydev)
oob_sum = np.zeros(len(dev))
oob_count = np.zeros(len(dev), dtype=int)
for estimator, draw in zip(forest.estimators_, forest.estimators_samples_):
    omitted = np.ones(len(dev), dtype=bool)
    omitted[draw] = False
    oob_sum[omitted] += estimator.predict(Xdev[omitted])
    oob_count[omitted] += 1
assert np.all(oob_count > 0)
oob = oob_sum / oob_count
assert np.allclose(oob, forest.oob_prediction_)
oob_mse = mean_squared_error(ydev, oob)
importance = pd.Series(forest.feature_importances_, index=features, name="impurity importance")
importance.sort_values(ascending=False).to_csv(out / "forest-importance.csv")
print(f"Forest OOB MSE = {oob_mse:.3f}; mean eligible trees = {oob_count.mean():.1f}")
print(importance.sort_values(ascending=False))
# %% [markdown]
# ## Choose a boosting stage
# Select tree count and learning rate by CV with depth fixed at 2. The plot uses
# an internal development split to illustrate the stages. The held-out MSE
# table evaluates the specified fits once. The lowest test entry does not
# retroactively choose the model.
# %%
boost = GridSearchCV(
    GradientBoostingRegressor(max_depth=2, random_state=318),
    {"n_estimators": [40, 80, 160], "learning_rate": [.03, .1]},
    cv=cv, scoring="neg_mean_squared_error",
)
boost.fit(Xdev, ydev)
fit_idx, val_idx = train_test_split(np.arange(len(dev)), test_size=.25, random_state=323)
boost_path = GradientBoostingRegressor(
    n_estimators=160, max_depth=2, learning_rate=boost.best_params_["learning_rate"],
    random_state=318,
)
boost_path.fit(Xdev[fit_idx], ydev[fit_idx])
staged_error = [
    mean_squared_error(ydev[val_idx], pred)
    for pred in boost_path.staged_predict(Xdev[val_idx])
]
results = pd.DataFrame([
    {"method": name, "test MSE": mean_squared_error(ytest, model.predict(Xtest))}
    for name, model in [("Pruned tree", tree), ("Bagging", bag), ("Random forest", forest), ("Boosting", boost)]
])
results.to_csv(out / "comparison.csv", index=False)
print(results.round(4).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
axes[0].plot(pruning["alpha"], pruning["CV MSE"], "o-", color="#00695c")
axes[0].axvline(tree.best_params_["ccp_alpha"], linestyle=":", color="#965411")
axes[0].set(xlabel="Pruning penalty (mean impurity scale)", ylabel="Development CV MSE")
axes[1].plot(np.arange(1, 161), staged_error, color="#00695c")
axes[1].set(xlabel="Boosting stage", ylabel="Internal validation MSE")
fig.savefig(out / "tree-selection.svg")
plt.show()
fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
plot_tree(classifier.best_estimator_, feature_names=features, max_depth=2, ax=ax, filled=True)
ax.set_title("Synthetic classification tree through depth two")
fig.savefig(out / "classification-tree.svg")
plt.show()
# %% [markdown]
# ## See Bayesian backfitting in a restricted tree space
#
# Use the first feature in a separate synthetic example with known noise
# variance. Each component may be a root or one of seven fixed stumps.
# The prior gives half its mass to a root and divides the rest across stumps.
# Independent Gaussian leaf priors shrink each tree contribution. A full
# BART implementation searches deeper topologies and can estimate noise variance.
#
# Given a partial residual r, each candidate leaf integrates out its
# Gaussian mean. For leaf count n, sum u, noise variance s2 and prior variance
# tau2, its log weight up to a shared term is
# -0.5 log(1 + n*tau2/s2) + 0.5 v*(u/s2)^2, with v = 1/(n/s2 + 1/tau2).
# Draw a topology from the normalized weights and then draw its leaf means.
# %%
x_bayes = rng.uniform(-1, 1, 120)
sigma = .45
y_bayes = (x_bayes > -.25) * 1.2 - (x_bayes > .5) * .8 + rng.normal(0, sigma, len(x_bayes))
grid = np.linspace(-1, 1, 201)
cuts = np.linspace(-.75, .75, 7)
train_leaves = [np.zeros(len(x_bayes), dtype=int)] + [(x_bayes >= cut).astype(int) for cut in cuts]
grid_leaves = [np.zeros(len(grid), dtype=int)] + [(grid >= cut).astype(int) for cut in cuts]
leaf_counts = [np.bincount(labels) for labels in train_leaves]
log_prior = np.log([.5] + [.5 / len(cuts)] * len(cuts))
components, sweeps, burn = 5, 350, 100
tau2 = .45 ** 2
s2 = sigma ** 2
train_components = np.full((components, len(x_bayes)), y_bayes.mean() / components)
grid_components = np.full((components, len(grid)), y_bayes.mean() / components)
draws = []
for sweep in range(sweeps):
    for k in range(components):
        # The arrays contain the newest values before k and the old values after k.
        partial = y_bayes - train_components[:k].sum(axis=0) - train_components[k + 1:].sum(axis=0)
        sums = [np.bincount(labels, weights=partial) for labels in train_leaves]
        variances = [1 / (counts / s2 + 1 / tau2) for counts in leaf_counts]
        log_weight = log_prior + np.array([
            np.sum(-.5 * np.log1p(counts * tau2 / s2) + .5 * v * (u / s2) ** 2)
            for counts, v, u in zip(leaf_counts, variances, sums)
        ])
        candidate = rng.choice(len(train_leaves), p=np.exp(log_weight - logsumexp(log_weight)))
        v = variances[candidate]
        leaf_mean = rng.normal(v * sums[candidate] / s2, np.sqrt(v))
        train_components[k] = leaf_mean[train_leaves[candidate]]
        grid_components[k] = leaf_mean[grid_leaves[candidate]]
    if sweep >= burn:
        draws.append(grid_components.sum(axis=0))

draws = np.array(draws)
posterior_mean = draws.mean(axis=0)
lower, upper = np.quantile(draws, [.05, .95], axis=0)
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.scatter(x_bayes, y_bayes, s=9, alpha=.4, label="Synthetic observations")
ax.plot(grid, posterior_mean, color="#00695c", label="Posterior mean")
ax.fill_between(grid, lower, upper, color="#78b4a6", alpha=.35, label="Pointwise 90% mean interval")
ax.set(xlabel="Input", ylabel="Response", title="Bayesian sum of roots and stumps")
ax.legend()
fig.savefig(out / "bayesian-stumps.svg")
plt.show()
pd.DataFrame(dict(x=grid, mean=posterior_mean, lower=lower, upper=upper)).to_csv(out / "bayesian-draw-summary.csv", index=False)
summary = {
    "pruned_tree_mse": float(results.loc[0, "test MSE"]),
    "forest_mse": float(results.loc[2, "test MSE"]),
    "forest_oob_mse": float(oob_mse),
    "boosting_mse": float(results.loc[3, "test MSE"]),
    "classification_accuracy": float(np.trace(confusion) / confusion.sum()),
    "retained_sweeps": len(draws),
    "posterior_mean_at_zero": float(posterior_mean[len(grid) // 2]),
}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
# %% [markdown]
# Explain why each row receives a different number of OOB predictions.
# Compare an OOB score with held-out test MSE. For the Bayesian example,
# explain why a partial residual omits the tree being updated and why a
# posterior interval for the mean excludes future response noise.
