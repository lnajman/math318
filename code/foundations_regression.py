# %% [markdown]
# # Foundations 3 · An explicit regression design
# Synthetic data; calculations do not reproduce Advertising, Credit, Auto, or
# Boston estimates. The workflow retains simple/multiple fits, functions, nested
# ANOVA/F comparisons, indicators, interactions, and transformed features.
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t, f

out = Path('outputs/foundations-regression'); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(31803)
n = 180
x = rng.normal(size=n); z = .5*x + rng.normal(size=n)
group = rng.integers(0, 3, size=n)
y = 2 + 1.3*x - .7*z + .8*(group==1) - .5*(group==2) + .6*x*z + rng.normal(0, .8, n)
frame = pd.DataFrame(dict(x=x,z=z,group=group,y=y))
frame.to_csv(out/'observations.csv', index=False)
# %% [markdown]
# Define a fitting function. Full-rank design and independent Gaussian errors
# with constant variance justify the exact reference distributions below.
# SVD/least-squares avoids computing an inverse to obtain the fitted coefficients.
# %%
def fit_ols(A, response):
    beta, _, rank, _ = np.linalg.lstsq(A, response, rcond=None)
    assert rank == A.shape[1]
    residual = response-A@beta
    df = len(response)-rank
    rss = float(residual@residual)
    covariance = (rss/df)*np.linalg.pinv(A.T@A)
    se = np.sqrt(np.diag(covariance))
    return dict(beta=beta, residual=residual, rss=rss, df=df, se=se, covariance=covariance)

simple = fit_ols(np.column_stack([np.ones(n), x]), y)
A = np.column_stack([np.ones(n), x, z, group==1, group==2])
B = np.column_stack([A, x*z])
base = fit_ols(A, y); full = fit_ols(B, y)
names = ['Intercept','x','z','group_1','group_2','x:z']
stat = full['beta']/full['se']; critical = t.ppf(.975, full['df'])
coeff = pd.DataFrame({'term':names, 'estimate':full['beta'],'SE':full['se'], 't':stat,
                      'p':2*t.sf(abs(stat),full['df']), 'lower':full['beta']-critical*full['se'],
                      'upper':full['beta']+critical*full['se']})
print(coeff.round(5).to_string(index=False)); coeff.to_csv(out/'coefficients.csv', index=False)
added_df = B.shape[1]-A.shape[1]
F = ((base['rss']-full['rss'])/added_df)/(full['rss']/full['df'])
assert np.isclose(F, stat[-1]**2)  # one added coefficient, same variance estimate
assert np.linalg.norm(B.T@full['residual']) < 1e-9
print('Nested-model F, p:', F, f.sf(F, added_df, full['df']))
print('Simple slope, conditional slope:', simple['beta'][1], full['beta'][1])
print('Design columns:', names, 'rank:', np.linalg.matrix_rank(B))
# %% [markdown]
# Add a quadratic feature as an explicit change in model family. This comparison
# is illustrative; selecting repeatedly by p-values changes inferential meaning.
# %%
quadratic = fit_ols(np.column_stack([B, x*x]), y)
leverage = np.sum((B@np.linalg.pinv(B.T@B))*B, axis=1)
assert np.isclose(leverage.sum(), B.shape[1])
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
axes[0].scatter(B@full['beta'], full['residual'], s=15); axes[0].axhline(0, color='#00695c')
axes[0].set(xlabel='Fitted synthetic mean', ylabel='Residual')
axes[1].scatter(leverage, full['residual'], s=15)
axes[1].set(xlabel='Leverage', ylabel='Residual')
fig.savefig(out/'regression-diagnostics.svg'); plt.show()
summary = {'nested_F':float(F), 'interaction_t_squared':float(stat[-1]**2),
           'r_squared':float(1-full['rss']/np.sum((y-y.mean())**2)),
           'residual_standard_error':float(np.sqrt(full['rss']/full['df'])), 'rank':B.shape[1]}
(out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
# %% [markdown]
# Checkpoint: derive each group's fitted intercept and the conditional x slope.
# Compare a coefficient table, a nested-model F test, and a residual plot: what
# question does each answer? Which sampling assumptions would heteroscedasticity
# violate? The original lab uses statsmodels and design specifications; here the
# underlying matrix calculations remain directly inspectable.
