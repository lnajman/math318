# %% [markdown]
# # Activity K · Margins, kernels, and generalization
# All observations are synthetic. Work through the geometric calculation and
# the kernel matrices first. Then use development folds to select a classifier,
# freeze it, and evaluate on the reserved sample.

# %%
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_circles
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

OUTPUT = Path("outputs/support-vectors")
OUTPUT.mkdir(parents=True, exist_ok=True)
COLORS = ["#317c91", "#a45a80"]


def save_figure(fig, name):
    fig.savefig(OUTPUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


# %% [markdown]
# ## Geometry and explicit features
# The first pair of panels uses exact radii. In the lift, the vertical
# coordinate is the squared radius, and a horizontal slice separates the rings.
# The next calculation verifies the weights in the degree-two polynomial kernel.

# %%
angle = np.arange(12) * (2 * np.pi / 12)
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), layout="constrained")
for radius, color, label in [(0.55, COLORS[0], "Inner ring"), (1.35, COLORS[1], "Outer ring")]:
    x1, x2 = radius * np.cos(angle), radius * np.sin(angle)
    axes[0].scatter(x1, x2, color=color, label=label)
    axes[1].scatter(x1, np.full_like(x1, radius**2), color=color)
axes[0].add_patch(plt.Circle((0, 0), 1, fill=False, linestyle="--", color="#17343c"))
axes[0].set(xlabel="$x_1$", ylabel="$x_2$", title="Original coordinates",
            xlim=(-1.55, 1.55), ylim=(-1.55, 1.55), aspect="equal")
axes[1].axhline(1, linestyle="--", color="#17343c", label="Slice at $r^2=1$")
axes[1].set(xlabel="$x_1$", ylabel="$r^2=x_1^2+x_2^2$", title="Lifted coordinates, projected",
            xlim=(-1.55, 1.55), ylim=(0, 2.13))
for ax in axes:
    ax.legend(loc="best", frameon=False)
save_figure(fig, "svm-lift")

points = np.array([[1, 2], [3, -1], [-1, 0], [0, 2]])
u, v = points.T
features = np.column_stack([np.ones(len(u)), np.sqrt(2)*u, np.sqrt(2)*v,
                            u*u, np.sqrt(2)*u*v, v*v])
poly_gram = (1 + points @ points.T)**2
np.testing.assert_allclose(features @ features.T, poly_gram, atol=1e-12)
print("Polynomial inner product for the first pair:", poly_gram[0, 1])

# %% [markdown]
# ## Read a Gram matrix
# At fixed spacing, off-diagonal entries decay with distance from the diagonal.
# Use the eigenvalues to check this finite matrix. The Gaussian formula supplies
# a valid kernel on all finite sets.

# %%
line = np.arange(5).reshape(-1, 1)
gram = rbf_kernel(line, gamma=0.15)
minimum_eigenvalue = np.linalg.eigvalsh(gram)[0]
assert minimum_eigenvalue > 0
np.testing.assert_allclose(gram, gram.T)
np.testing.assert_allclose(np.diag(gram), 1)
pd.DataFrame(gram, index=np.arange(1, 6), columns=np.arange(1, 6)).to_csv(OUTPUT / "gram.csv")
fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
image = ax.imshow(gram, cmap="viridis", vmin=0, vmax=1)
ax.set(xlabel="Observation $j$", ylabel="Observation $i$",
       xticks=np.arange(5), yticks=np.arange(5), xticklabels=np.arange(1, 6), yticklabels=np.arange(1, 6))
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{gram[i, j]:.2f}", ha="center", va="center",
                color="#161c26" if gram[i, j] > .58 else "white")
fig.colorbar(image, ax=ax, label="Radial similarity")
save_figure(fig, "svm-gram")

# %% [markdown]
# ## Check slack, support vectors, and software C
# Use the canonical score scale of a fitted linear SVC. Values at 0 are on
# the decision boundary. Values at +1 or −1 are on the margin boundaries.
# Compute each point's minimum slack and reconstruct the linear score.

# %%
linear_x, linear_y = make_blobs(n_samples=80, centers=[(-.8, 0), (.8, 0)],
                               cluster_std=.8, random_state=318)
linear_y = 2*linear_y - 1
margin_rows = []
for penalty in [0.05, 0.5, 20]:
    model = SVC(kernel="linear", C=penalty).fit(linear_x, linear_y)
    score = model.decision_function(linear_x)
    slack = np.maximum(0, 1 - linear_y*score)
    rebuilt = (linear_x @ model.support_vectors_.T) @ model.dual_coef_[0] + model.intercept_[0]
    np.testing.assert_allclose(rebuilt, score, atol=1e-9)
    margin_rows.append({
        "C_penalty": penalty,
        "margin": 1/np.linalg.norm(model.coef_),
        "summed_slack": slack.sum(),
        "support_vectors": model.support_.size,
        "training_errors": np.sum(model.predict(linear_x) != linear_y),
    })
margins = pd.DataFrame(margin_rows)
margins.to_csv(OUTPUT / "linear-margins.csv", index=False)
print(margins.to_string(index=False))

# %% [markdown]
# ## Freeze a choice using development folds
# One input is measured on a larger scale. Keep the standardizer in the
# fitted pipeline so each CV split estimates scaling with its training rows.

# %%
x, y = make_circles(n_samples=320, factor=0.47, noise=0.11, random_state=318)
x[:, 1] *= 5
development, test = train_test_split(np.arange(len(y)), test_size=0.25,
                                     stratify=y, random_state=318)
assert np.intersect1d(development, test).size == 0
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=318).split(x[development], y[development]))
for fit, validate in folds:
    assert np.intersect1d(development[fit], development[validate]).size == 0

pipeline = make_pipeline(StandardScaler(), SVC())
search = GridSearchCV(
    pipeline,
    [{"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
     {"svc__kernel": ["poly"], "svc__C": [0.1, 1, 10], "svc__degree": [2, 3], "svc__coef0": [1]},
     {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10], "svc__gamma": [0.1, 0.5, 2, 10]}],
    cv=folds,
    scoring="accuracy",
    refit=True,
).fit(x[development], y[development])
results = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
results.to_csv(OUTPUT / "kernel-cv.csv", index=False)
np.testing.assert_allclose(search.best_estimator_.named_steps["standardscaler"].mean_, x[development].mean(axis=0))
print("Frozen choice:", search.best_params_, "CV accuracy:", round(search.best_score_, 4))

# %% [markdown]
# ## Open the test set
# Predict and rebuild the fitted decision scores from the selected support
# vectors. Sweep the unchanged scores to calculate ROC. The model choice was
# completed before reading the test accuracy or area under the curve.

# %%
fitted = search.best_estimator_
classifier = fitted.named_steps["svc"]
x_test_scaled = fitted.named_steps["standardscaler"].transform(x[test])
if classifier.kernel == "rbf":
    kernel_matrix = rbf_kernel(x_test_scaled, classifier.support_vectors_, gamma=search.best_params_["svc__gamma"])
elif classifier.kernel == "poly":
    gamma_scale = 1/(x_test_scaled.shape[1]*fitted.named_steps["standardscaler"].transform(x[development]).var())
    kernel_matrix = (gamma_scale*x_test_scaled @ classifier.support_vectors_.T + classifier.coef0)**classifier.degree
else:
    kernel_matrix = x_test_scaled @ classifier.support_vectors_.T
score_test = fitted.decision_function(x[test])
np.testing.assert_allclose(kernel_matrix @ classifier.dual_coef_[0] + classifier.intercept_[0], score_test, atol=1e-8)
predicted = fitted.predict(x[test])
test_accuracy = accuracy_score(y[test], predicted)
print("Test confusion matrix (rows are observed):")
print(confusion_matrix(y[test], predicted))

score_dev = fitted.decision_function(x[development])
fig, ax = plt.subplots(figsize=(5.1, 4.0), layout="constrained")
for labels, score, name, color in [(y[development], score_dev, "Development", "#317c91"),
                                   (y[test], score_test, "Test", "#a45a80")]:
    fpr, tpr, _ = roc_curve(labels, score)
    auc = roc_auc_score(labels, score)
    ax.step(fpr, tpr, where="post", label=f"{name} (AUC {auc:.3f})", color=color, lw=2)
ax.plot([0, 1], [0, 1], linestyle="--", color="#778388")
ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
ax.legend(loc="lower right", frameon=False)
save_figure(fig, "svm-roc")

role = np.full(len(y), "development", dtype=object)
role[test] = "test"
pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "class": y, "role": role}).to_csv(
    OUTPUT / "synthetic-inputs.csv", index_label="row_id"
)

# %% [markdown]
# ## Compare multiclass constructions
# With four classes, inspect the six pairwise scores, four transformed
# per-class scores from the pairwise fit, and four truly one-versus-all
# scores. Rebuild pairwise vote counts and compare the untied winners.

# %%
multi_x, multi_y = make_blobs(n_samples=144, centers=[(-2, 0), (0, 2), (2, 0), (0, -2)],
                             cluster_std=0.85, random_state=318)
fit_x, check_x, fit_y, check_y = train_test_split(multi_x, multi_y, stratify=multi_y,
                                                test_size=1/3, random_state=318)
ovo = SVC(C=10, gamma=1, decision_function_shape="ovo").fit(fit_x, fit_y)
ova = OneVsRestClassifier(SVC(C=10, gamma=1)).fit(fit_x, fit_y)
pair_scores = ovo.decision_function(check_x)
votes = np.zeros((len(check_x), len(ovo.classes_)), dtype=int)
for column, (first, second) in enumerate(combinations(range(len(ovo.classes_)), 2)):
    winner = np.where(pair_scores[:, column] > 0, first, second)
    votes[np.arange(len(votes)), winner] += 1
untied = (votes == votes.max(axis=1, keepdims=True)).sum(axis=1) == 1
np.testing.assert_array_equal(ovo.predict(check_x)[untied], ovo.classes_[votes.argmax(axis=1)][untied])
ovo.set_params(decision_function_shape="ovr")
transformed_scores = ovo.decision_function(check_x)
np.testing.assert_array_equal(ovo.predict(check_x)[untied], ovo.classes_[votes.argmax(axis=1)][untied])
print("Pairwise, transformed, and one-versus-all score shapes:",
      pair_scores.shape, transformed_scores.shape, ova.decision_function(check_x).shape)

summary = {
    "quadratic_kernel_first_pair": int(poly_gram[0, 1]),
    "gram_minimum_eigenvalue": float(minimum_eigenvalue),
    "selected_parameters": search.best_params_,
    "cv_accuracy": float(search.best_score_),
    "test_accuracy": float(test_accuracy),
    "test_auc": float(roc_auc_score(y[test], score_test)),
    "pair_classifiers": pair_scores.shape[1],
    "one_vs_all_classifiers": len(ova.estimators_),
    "untied_vote_checks": int(untied.sum()),
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
