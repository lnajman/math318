# %% [markdown]
# # Polynomial and step-function models
# MATH 318 · Chapter 7 · Activity G
#
# New synthetic wage-like responses, age, and education. These are not Wage
# records. Compare function spaces, pointwise uncertainty, nested F tests,
# polynomial logistic regression, and explicit bin coding.

# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit
from scipy.stats import f as f_distribution, t as t_distribution
from sklearn.model_selection import KFold, train_test_split

OUT = Path("outputs/polynomial-steps"); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.hashsalt":"math318-poly"})
rng = np.random.default_rng(7418)
age = rng.uniform(18,80,240); education = rng.integers(0,4,len(age))
u = (age-18)/62
y = 170+105*u-70*u**2+20*u**3+15*education+rng.normal(0,30,len(age))
high = (y>250).astype(float)
dev_id,test_id = train_test_split(np.arange(len(y)),test_size=60,random_state=71)
x_dev,y_dev,z_dev = age[dev_id],y[dev_id],high[dev_id]
folds = list(KFold(5,shuffle=True,random_state=72).split(x_dev))

# %% [markdown]
# ## 1. Fit the same polynomial space in stable coordinates
# A training QR transform changes coefficient coordinates, not the fitted
# polynomial space. Reuse its center, scale, and triangular factor on new x.

# %%
def polynomial_fit(x,degree):
    center,scale = x.mean(),x.std()
    V = np.vander((x-center)/scale,degree+1,increasing=True)
    Q,R = np.linalg.qr(V,mode="reduced")
    return Q,(center,scale,R)

def polynomial_transform(x,state):
    center,scale,R = state
    V = np.vander((np.asarray(x)-center)/scale,len(R),increasing=True)
    return np.linalg.solve(R.T,V.T).T

def ols(A,response):
    beta,_,rank,_ = np.linalg.lstsq(A,response,rcond=None)
    if rank != A.shape[1]: raise ValueError("Full-rank design required")
    rss = float(np.sum((response-A@beta)**2))
    sigma2 = rss/(len(response)-rank)
    return {"beta":beta,"rss":rss,"rank":rank,"sigma2":sigma2,
            "cov":sigma2*np.linalg.inv(A.T@A)}

Q4,state4 = polynomial_fit(x_dev,4); fit4 = ols(Q4,y_dev)
grid = np.linspace(18,80,180); A0 = polynomial_transform(grid,state4)
mean4 = A0@fit4["beta"]
mean_se = np.sqrt(np.einsum("ij,jk,ik->i",A0,fit4["cov"],A0))
critical = t_distribution.ppf(.975,len(y_dev)-5)
prediction_se = np.sqrt(mean_se**2+fit4["sigma2"])
interval_table = pd.DataFrame({"age":grid,"mean":mean4,"mean_se":mean_se,
    "mean_lower":mean4-critical*mean_se,"mean_upper":mean4+critical*mean_se,
    "prediction_lower":mean4-critical*prediction_se,"prediction_upper":mean4+critical*prediction_se})
fig,ax = plt.subplots(figsize=(7.2,4.4))
ax.scatter(x_dev,y_dev,s=12,color="#87999e",alpha=.45,zorder=3)
ax.fill_between(grid,interval_table.prediction_lower,interval_table.prediction_upper,color="#e8e2cf",label="Pointwise prediction interval")
ax.fill_between(grid,interval_table.mean_lower,interval_table.mean_upper,color="#b9d6c8",label="Pointwise mean interval")
ax.plot(grid,mean4,color="#00695c",label="Degree 4")
ax.set(xlabel="Synthetic age",ylabel="Synthetic wage-like response");ax.legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(OUT/"polynomial-intervals.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)

# %% [markdown]
# ## 2. Compare nested degrees and include education controls
# Pairwise F=t² uses the same larger model's residual variance. A sequential
# ANOVA using one common full-model variance is also saved, so the two
# denominator conventions are not silently mixed. These are fixed-model tests.

# %%
Q5,state5 = polynomial_fit(x_dev,5)
full5 = ols(Q5,y_dev)
anova_rows = []
education_dummies = (education[dev_id,None]==np.arange(1,4)).astype(float)
for adjusted in [False,True]:
    for degree in range(2,6):
        smaller = Q5[:,:degree]; larger = Q5[:,:degree+1]
        if adjusted:
            smaller = np.column_stack([smaller,education_dummies])
            larger = np.column_stack([larger,education_dummies])
        reduced,full = ols(smaller,y_dev),ols(larger,y_dev)
        statistic = (reduced["rss"]-full["rss"])/full["sigma2"]
        t_squared = full["beta"][degree]**2/full["cov"][degree,degree]
        common = (reduced["rss"]-full["rss"])/full5["sigma2"] if not adjusted else np.nan
        common_t = full5["beta"][degree]**2/full5["cov"][degree,degree] if not adjusted else np.nan
        anova_rows.append({"education_adjusted":adjusted,"larger_degree":degree,
            "F_pairwise":statistic,"p_pairwise":f_distribution.sf(statistic,1,len(y_dev)-full["rank"]),
            "t_squared_pairwise":t_squared,"F_common_full":common,"t_squared_common_full":common_t})
anova_table = pd.DataFrame(anova_rows)
assert np.allclose(anova_table.F_pairwise,anova_table.t_squared_pairwise)
print(anova_table.round(5).to_string(index=False))

# %% [markdown]
# ## 3. Fit polynomial logistic regression and invert logit intervals
# Here the binary outcome really is synthetic y>250. The threshold matches
# the original question, but the observations and fitted probabilities are new.

# %%
def logistic_fit(A,response,penalty=None):
    P = np.zeros((A.shape[1],A.shape[1])) if penalty is None else penalty
    beta = np.zeros(A.shape[1])
    def objective(b):
        eta=A@b
        return float(np.sum(np.logaddexp(0,eta)-response*eta)+.5*b@P@b)
    for iteration in range(120):
        probability=expit(A@beta)
        gradient=A.T@(probability-response)+P@beta
        H=A.T@((probability*(1-probability))[:,None]*A)+P
        if np.max(np.abs(gradient))<1e-7:break
        step=np.linalg.solve(H,gradient);rate=1.
        while objective(beta-rate*step)>objective(beta)-1e-4*rate*(gradient@step):
            rate*=.5
            if rate<1e-10:raise RuntimeError("Logistic line search failed")
        beta-=rate*step
    else:raise RuntimeError(f"Logistic fit did not converge; gradient={np.max(np.abs(gradient)):.3g}; decrement={gradient@step:.3g}")
    return {"beta":beta,"cov":np.linalg.inv(H),"gradient":gradient,"iterations":iteration}

logit4 = logistic_fit(Q4,z_dev)
eta = A0@logit4["beta"]
eta_se=np.sqrt(np.einsum("ij,jk,ik->i",A0,logit4["cov"],A0))
logit_table=pd.DataFrame({"age":grid,"logit":eta,"logit_se":eta_se,
    "probability":expit(eta),"lower":expit(eta-1.96*eta_se),"upper":expit(eta+1.96*eta_se)})
fig,ax=plt.subplots(figsize=(7.2,4.2))
ax.scatter(x_dev,np.where(z_dev==1,.99,.01),marker="|",s=32,color="#87999e",alpha=.6)
ax.plot(grid,logit_table.probability,color="#00695c")
ax.fill_between(grid,logit_table.lower,logit_table.upper,color="#b9d6c8",alpha=.7)
ax.set(xlabel="Synthetic age",ylabel="P(synthetic response > 250)",ylim=(0,1))
fig.tight_layout();fig.savefig(OUT/"polynomial-logistic.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)

# %% [markdown]
# ## 4. Inspect bins and coding
# All bin indicators without an intercept estimate bin means. An intercept
# plus K-1 indicators gives identical predictions. Our intervals use < on the
# upper boundary: an exact cutpoint belongs to the bin on its right.

# %%
def step_matrix(x,cuts):
    labels=np.searchsorted(cuts,np.asarray(x),side="right")
    return np.eye(len(cuts)+1)[labels]

cuts=np.array([35.,50.,65.]);D=step_matrix(x_dev,cuts);step_fit=ols(D,y_dev)
reference_design=np.column_stack([np.ones(len(x_dev)),D[:,1:]])
reference_fit=ols(reference_design,y_dev)
assert np.allclose(D@step_fit["beta"],reference_design@reference_fit["beta"])
bin_table=pd.DataFrame({"bin":np.arange(1,5),"count":D.sum(axis=0).astype(int),"mean":step_fit["beta"]})
fig,ax=plt.subplots(figsize=(7.2,4.2));ax.scatter(x_dev,y_dev,s=12,color="#87999e",alpha=.45)
ax.plot(grid,step_matrix(grid,cuts)@step_fit["beta"],color="#00695c")
for knot in cuts:ax.axvline(knot,color="#a85b1a",linestyle=":",linewidth=.8)
ax.set(xlabel="Synthetic age",ylabel="Fitted bin mean");fig.tight_layout()
fig.savefig(OUT/"step-functions.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)

# %% [markdown]
# ## 5. Refit learned bases inside CV, then freeze
# Polynomial QR coordinates and quantile cutpoints are learned using only
# training rows. Choose method and complexity by pooled CV MSE. Refit on all
# development rows, then evaluate the frozen procedure on the reserved sample.

# %%
candidates=[("polynomial",d) for d in range(1,7)]+[("quantile steps",k) for k in [2,4,6]]
def fit_candidate(method,size,x,response):
    if method=="polynomial":A,state=polynomial_fit(x,size)
    else:
        state=np.quantile(x,np.arange(1,size)/size);A=step_matrix(x,state)
    return state,ols(A,response)

def candidate_predict(method,state,fitted,x):
    A=polynomial_transform(x,state) if method=="polynomial" else step_matrix(x,state)
    return A@fitted["beta"]

cv_rows=[];oof_predictions={}
for method,size in candidates:
    oof=np.empty(len(y_dev))
    for train,valid in folds:
        state,fitted=fit_candidate(method,size,x_dev[train],y_dev[train])
        oof[valid]=candidate_predict(method,state,fitted,x_dev[valid])
    oof_predictions[(method,size)]=oof
    cv_rows.append({"method":method,"size":size,"cv_mse":np.mean((y_dev-oof)**2)})
cv_table=pd.DataFrame(cv_rows)
chosen=cv_table.sort_values(["cv_mse","size","method"]).iloc[0]
chosen_method,chosen_size=str(chosen.method),int(chosen['size'])
final_state,final_fit=fit_candidate(chosen_method,chosen_size,x_dev,y_dev)
test_mse=float(np.mean((y[test_id]-candidate_predict(chosen_method,final_state,final_fit,age[test_id]))**2))
fig,ax=plt.subplots(figsize=(7.2,4.2))
for method in cv_table.method.unique():
    tab=cv_table[cv_table.method==method];ax.plot(tab['size'],tab.cv_mse,"o-",label=method)
ax.set(xlabel="Degree or number of bins (different model families)",ylabel="CV MSE");ax.legend(frameon=False)
fig.tight_layout();fig.savefig(OUT/"polynomial-step-cv.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)

# %% [markdown]
# ## 6. Save and interpret
# The degree-four intervals are fixed-model demonstrations, not simultaneous
# or post-selection guarantees. The reserved result belongs to the CV-selected
# procedure. A significant nested-model test is not a prediction-error score.

# %%
for name,table in [("intervals",interval_table),("nested-tests",anova_table),("logistic",logit_table),
                   ("bins",bin_table),("cv",cv_table)]:table.to_csv(OUT/f"{name}.csv",index=False)
pd.DataFrame({"age":age,"education":education,"response":y,"high":high,
    "split":np.where(np.isin(np.arange(len(y)),dev_id),"development","test")}).to_csv(OUT/"observations.csv",index=False)
summary={"n_development":len(dev_id),"n_test":len(test_id),"selected_method":chosen_method,
    "selected_size":chosen_size,"selected_cv_mse":float(chosen.cv_mse),"test_mse":test_mse,
    "coding_max_difference":float(np.max(np.abs(D@step_fit['beta']-reference_design@reference_fit['beta']))),
    "logistic_events":int(z_dev.sum()),"F_t2_max_difference":float(np.max(abs(anova_table.F_pairwise-anova_table.t_squared_pairwise)))}
(OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
