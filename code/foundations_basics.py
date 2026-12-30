# %% [markdown]
# # Foundations 1 · From observations to a learning procedure
# All observations below are synthetic. This activity also retains the original
# Chapter 2 lab's Python, NumPy, pandas, indexing, plotting, and summary skills.
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

out = Path('outputs/foundations-basics'); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(31801)
x = rng.uniform(-2, 2, 180)
y = 1 + 1.5*x - .7*x*x + rng.normal(0, .65, len(x))
frame = pd.DataFrame({'x': x, 'y': y}, index=[f'case-{i}' for i in range(len(x))])
frame.to_csv(out/'observations.csv', index_label='case')
loaded = pd.read_csv(out/'observations.csv', index_col='case')
print('CSV shape and missingness:', loaded.shape, loaded.isna().sum().to_dict())
print(loaded.describe().round(3))
# %% [markdown]
# `loc` selects by label; `iloc` selects by position. Boolean conditions select
# observations. An index need not be a row number. Inspect `help(np.arange)` or
# `help(pd.DataFrame.loc)` interactively for documentation.
# %%
print(loaded.loc['case-2', 'x'], loaded.iloc[2, 0])
print('Positive x rows:', len(loaded.loc[loaded.x > 0]))
sequence = np.arange(12).reshape(3, 4)
print('Submatrix:', sequence[np.ix_([0, 2], [1, 3])])
print('Slice:', sequence[:, 1:3], 'Boolean:', sequence[sequence % 2 == 0])
print('Sequence:', np.linspace(0, 1, 5))
# %% [markdown]
# Split whole observations before selecting polynomial degree. The final test
# partition does not participate in degree selection. Pipeline fit/transform
# keeps a reproducible feature definition.
# %%
train, other = train_test_split(np.arange(len(x)), test_size=.4, random_state=318)
valid, test = train_test_split(other, test_size=.5, random_state=318)
rows = []
for degree in range(1, 13):
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(x[train, None], y[train])
    mse = lambda ix: float(np.mean((y[ix]-model.predict(x[ix, None]))**2))
    rows.append({'degree': degree, 'training_mse': mse(train), 'validation_mse': mse(valid)})
results = pd.DataFrame(rows)
best = int(results.loc[results.validation_mse.idxmin(), 'degree'])
chosen = make_pipeline(PolynomialFeatures(best), LinearRegression()).fit(x[train, None], y[train])
test_mse = float(np.mean((y[test]-chosen.predict(x[test, None]))**2))
print(results.round(4).to_string(index=False)); print(f'Chosen degree: {best}; test MSE: {test_mse:.4f}')
results.to_csv(out/'degree-comparison.csv', index=False)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
axes[0].scatter(x[train], y[train], s=14, label='Training observations')
grid = np.linspace(-2, 2, 200)
axes[0].plot(grid, chosen.predict(grid[:, None]), color='#00695c', label=f'Chosen degree {best}')
axes[0].set(xlabel='Synthetic feature x', ylabel='Synthetic response y'); axes[0].legend()
axes[1].plot(results.degree, results.training_mse, label='Training')
axes[1].plot(results.degree, results.validation_mse, label='Validation')
axes[1].set(xlabel='Polynomial degree', ylabel='Mean squared error'); axes[1].legend()
fig.savefig(out/'learning-procedure.svg'); plt.show()
summary = {'chosen_degree': best, 'test_mse': test_mse, 'n_train': len(train), 'n_validation': len(valid), 'n_test': len(test)}
(out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
# %% [markdown]
# Checkpoint: explain why selecting degree using the test column would change
# the meaning of its error. Which operations above are labeling, fitting,
# choosing, and assessment? Why can train and validation curves disagree?
