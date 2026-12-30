# %% [markdown]
# # Foundations 2 · Conditional means, bias/variance, and KNN
# All calculations use synthetic distributions with known generating functions.
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from scipy.special import expit

out = Path('outputs/foundations-learning'); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(31802)
truth = lambda x: 1 + x - .7*x*x
sigma = .5
x0 = .6
rows = []
for degree in [1, 2, 8]:
    predictions = []
    for repetition in range(500):
        x = rng.uniform(-2, 2, 80)
        y = truth(x) + rng.normal(0, sigma, len(x))
        beta = np.linalg.lstsq(np.vander(x, degree+1, increasing=True), y, rcond=None)[0]
        predictions.append(float((np.vander([x0], degree+1, increasing=True) @ beta).item()))
    pred = np.array(predictions)
    bias2 = float((pred.mean()-truth(x0))**2)
    variance = float(pred.var(ddof=0))
    # Integrate new-response noise analytically, averaging over fitted training samples.
    risk = float(np.mean((pred-truth(x0))**2) + sigma*sigma)
    assert np.isclose(risk, bias2+variance+sigma*sigma)
    rows.append(dict(degree=degree, bias_squared=bias2, variance=variance, noise=sigma*sigma, risk=risk))
bias = pd.DataFrame(rows); print(bias.round(5).to_string(index=False))
bias.to_csv(out/'bias-variance.csv', index=False)
# %% [markdown]
# Select K using CV on development observations. Feature standardization is
# learned inside each fold through the pipeline. The held-out test is used once.
# %%
X = rng.normal(size=(500, 2))
posterior = expit(2*X[:, 0] + .8*X[:, 1])
y = rng.binomial(1, posterior)
train, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=318, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=318)
rows = []
for k in [1, 3, 5, 11, 21, 51, 101]:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    score = cross_val_score(model, X[train], y[train], cv=cv, scoring='accuracy')
    rows.append({'k': k, 'cv_error': float(1-score.mean())})
knn = pd.DataFrame(rows); best = int(knn.loc[knn.cv_error.idxmin(), 'k'])
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best)).fit(X[train], y[train])
error = float(np.mean(model.predict(X[test]) != y[test]))
print(knn.round(4).to_string(index=False)); print('Test error:', error)
knn.to_csv(out/'knn-selection.csv', index=False)
pd.DataFrame({'x1': X[:,0], 'x2': X[:,1], 'y':y, 'true_probability':posterior}).to_csv(out/'observations.csv', index=False)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
bias.set_index('degree')[['bias_squared','variance','noise']].plot.bar(stacked=True, ax=axes[0])
axes[0].set(xlabel='Polynomial degree', ylabel='Squared prediction error at x = 0.6')
axes[1].plot(knn.k, knn.cv_error, 'o-', color='#00695c')
axes[1].set(xlabel='Number of neighbors K', ylabel='Five-fold CV classification error')
fig.savefig(out/'bias-knn.svg'); plt.show()
summary = {'chosen_k': best, 'test_error':error, 'noise_variance':sigma*sigma, 'n_repetitions':500}
(out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
# %% [markdown]
# Checkpoint: distinguish randomness in the new response from randomness across
# training samples. Why does this bias/variance experiment know the truth while
# an ordinary real-data assessment does not? Why standardize inside the folds?
