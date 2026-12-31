# %% [markdown]
# # Foundations 4 · Probabilities, decisions, and count means
# All observations are synthetic. The original Smarket, Caravan, Default,
# SAheart, Iris, and Bikeshare cases are discussed in the companion, not refitted.
# %%
from inspect import signature
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit, logsumexp, gammaln
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

out = Path('outputs/foundations-classification'); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(31804)
X = rng.normal(size=(1200, 3)); probability = expit(-2.4 + 1.4*X[:,0] - .8*X[:,1])
y = rng.binomial(1, probability)
train, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=318, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=318)
ks = [3, 11, 31, 71]
cv_errors = [1-cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
                             X[train],y[train],cv=cv).mean() for k in ks]
chosen_k = ks[int(np.argmin(cv_errors))]
# Both parameters specify the same L2 penalty, with C = 1 / alpha.
if 'alpha' in signature(LogisticRegression).parameters:
    logistic_penalty = {'alpha': 1e-6}
else:
    logistic_penalty = {'C': 1e6}
models = {'Logistic':make_pipeline(StandardScaler(),LogisticRegression(**logistic_penalty)),
          'LDA':LinearDiscriminantAnalysis(), 'QDA':QuadraticDiscriminantAnalysis(),
          'Gaussian NB':GaussianNB(),
          'KNN':make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=chosen_k))}
rows = []; fig, axes = plt.subplots(1, 2, figsize=(10,4), constrained_layout=True)
for name, model in models.items():
    model.fit(X[train],y[train]); p = model.predict_proba(X[test])[:,1]
    tn, fp, fn, tp = confusion_matrix(y[test],p>=.5,labels=[0,1]).ravel()
    rows.append(dict(method=name, error=(fp+fn)/len(test), false_positive_rate=fp/(fp+tn),
                     false_negative_rate=fn/(fn+tp), precision=tp/(tp+fp) if tp+fp else 0,
                     auc=roc_auc_score(y[test],p)))
    fpr,tpr,_ = roc_curve(y[test],p); axes[0].plot(fpr,tpr,label=name)
results = pd.DataFrame(rows); print(results.round(4).to_string(index=False))
results.to_csv(out/'classification-comparison.csv',index=False)
axes[0].set(xlabel='False-positive rate',ylabel='True-positive rate'); axes[0].legend(fontsize=8)
# %% [markdown]
# A chronological workflow instead trains only on earlier observations; do not
# shuffle a time series when that violates the target prediction task. Threshold
# selection and K selection belong in development data, not in the final test.
# Multinomial regression and Poisson regression illustrate two GLM extensions.
# %%
time = np.arange(len(y)); chronological_train = time < 900
chronological_model = LogisticRegression(**logistic_penalty).fit(X[chronological_train], y[chronological_train])
chronological_error = float(np.mean(chronological_model.predict(X[~chronological_train]) != y[~chronological_train]))
scores = np.column_stack([X[:,0], X[:,1], np.zeros(len(X))])
class_probability = np.exp(scores-logsumexp(scores,axis=1,keepdims=True))
y_multi = np.array([rng.choice(3,p=p) for p in class_probability])
multi = LogisticRegression(**logistic_penalty).fit(X[train], y_multi[train])
assert np.allclose(multi.predict_proba(X[test]).sum(axis=1),1)
assert np.allclose(np.exp(scores-logsumexp(scores,axis=1,keepdims=True)),
                   np.exp(scores+7-logsumexp(scores+7,axis=1,keepdims=True)))
# Month categories use a reference-level indicator; hour is represented by sine
# and cosine here, an explicitly different synthetic model from source contrasts.
month = rng.integers(0,12,800); hour = rng.integers(0,24,800); temp = rng.uniform(0,1,800)
D = np.column_stack([np.ones(800),temp,np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24)] +
                    [(month==j).astype(float) for j in range(1,12)])
beta = np.r_[1,.8,.4,-.2,np.linspace(-.2,.3,11)]
counts = rng.poisson(np.exp(D@beta))
def objective(b):
    eta=D@b; return float(np.sum(np.exp(eta)-counts*eta+gammaln(counts+1)))
def gradient(b): return D.T@(np.exp(D@b)-counts)
fit = minimize(objective,np.zeros(D.shape[1]),jac=gradient,method='BFGS',options={'gtol':1e-6})
assert np.linalg.norm(gradient(fit.x),ord=np.inf) < 1e-4
mu = np.exp(D@fit.x)
pearson = float(np.sum((counts-mu)**2/mu)/(len(counts)-D.shape[1]))
pd.DataFrame(dict(month=month,hour=hour,temp=temp,count=counts,fitted_mean=mu)).to_csv(out/'count-observations.csv',index=False)
axes[1].scatter(mu,counts-mu,s=10); axes[1].axhline(0,color='#00695c')
axes[1].set(xlabel='Poisson fitted mean',ylabel='Count residual')
fig.savefig(out/'classification-counts.svg'); plt.show()
summary = {'chosen_k':chosen_k,'logistic_test_auc':float(results.iloc[0].auc),
           'chronological_test_error':chronological_error,'poisson_pearson_dispersion':pearson,
           'poisson_gradient_max':float(np.max(abs(gradient(fit.x))))}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
# %% [markdown]
# Checkpoint: why can low error coexist with many missed positives? Compare
# ranking, calibration, and threshold choice. Explain the softmax invariance
# check, the reference-category design, and what overdispersion would change in
# Poisson inference. The source's mixed-feature naïve Bayes toy remains in the
# companion; GaussianNB here illustrates only the all-Gaussian special case.
