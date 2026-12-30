# %% [markdown]
# # Additive Gaussian and logistic models
# MATH 318 · Chapter 7 · Activity I
#
# New synthetic age, year, education, wage-like response, and y>250 labels.
# Fixed natural-spline bases, exact curvature penalties, centered component
# effects, nested tests, and logistic fitting preserve the original operations
# without requiring a book-data download or an additional GAM package.

# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.linalg import block_diag
from scipy.special import expit
from scipy.stats import f as f_distribution
from sklearn.model_selection import KFold,train_test_split

OUT=Path("outputs/additive-models");OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.hashsalt":"math318-additive"})

def natural_basis(values,nodes):
    values=np.asarray(values);nodes=np.asarray(nodes)
    spline=CubicSpline(nodes,np.eye(len(nodes)),axis=0,bc_type="natural",extrapolate=False)
    result=spline(np.clip(values,nodes[0],nodes[-1]))
    result+=np.minimum(values-nodes[0],0)[:,None]*spline(nodes[0],1)
    result+=np.maximum(values-nodes[-1],0)[:,None]*spline(nodes[-1],1)
    return result

def curvature_penalty(nodes):
    h=np.diff(nodes);n=len(nodes)
    Q=np.zeros((n,n-2))
    for j in range(n-2):Q[j:j+3,j]=[1/h[j],-1/h[j]-1/h[j+1],1/h[j+1]]
    R=np.diag((h[:-1]+h[1:])/3)
    R+=np.diag(h[1:-1]/6,1)+np.diag(h[1:-1]/6,-1)
    return Q@np.linalg.solve(R,Q.T)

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

# %% [markdown]
# ## 1. Build centered additive components
# Each smooth has empirical training mean zero, separating the intercept from
# component constants. Transform held-out rows using the same knots/centers.
# Education levels 0..4 are declared in advance, not discovered from test rows.

# %%
rng=np.random.default_rng(7420)
age=rng.uniform(18,80,240);year=rng.integers(2003,2010,240)
education=np.tile(np.arange(5),48);rng.shuffle(education)
u,v=(age-18)/62,(year-2003)/6
y=165+60*np.sin(np.pi*u)+15*u+18*v+12*education+rng.normal(0,25,240)
z=(y>250).astype(float);X=np.column_stack([age,year,education])
dev_id,test_id=train_test_split(np.arange(len(y)),test_size=60,random_state=75)
X_dev,y_dev,z_dev=X[dev_id],y[dev_id],z[dev_id]
folds=list(KFold(5,shuffle=True,random_state=76).split(X_dev))

def additive_design(features,age_form="natural",year_form="natural",m_age=3,m_year=3,state=None):
    fitting=state is None
    if fitting:state={"forms":[age_form,year_form],"terms":[]}
    blocks=[];penalties=[];slices=[];start=1
    for j,(origin,unit,m) in enumerate([(18,62,m_age),(2003,6,m_year)]):
        values=(features[:,j]-origin)/unit
        form=state["forms"][j]
        if fitting:
            nodes=np.r_[values.min(),np.quantile(values,np.arange(1,m+1)/(m+1)),values.max()] if form=="natural" else None
            term={"nodes":nodes}
        else:term=state["terms"][j];nodes=term["nodes"]
        if form=="natural":
            B=natural_basis(values,nodes)[:,1:];P=curvature_penalty(nodes)[1:,1:]
        elif form=="linear":B=values[:,None];P=np.zeros((1,1))
        elif form=="none":B=np.empty((len(features),0));P=np.empty((0,0))
        else:raise ValueError(form)
        if fitting:term["mean"]=B.mean(axis=0);state["terms"].append(term)
        B=B-term["mean"];blocks.append(B);penalties.append(P)
        slices.append(slice(start,start+B.shape[1]));start+=B.shape[1]
    F=(features[:,2,None]==np.arange(1,5)).astype(float)
    if fitting:state["factor_mean"]=F.mean(axis=0)
    F-=state["factor_mean"];blocks.append(F);penalties.append(np.zeros((4,4)))
    slices.append(slice(start,start+4))
    A=np.column_stack([np.ones(len(features)),*blocks])
    return A,state,block_diag(np.zeros((1,1)),*penalties),slices

def gaussian_additive(features,response,age_form="natural",year_form="natural",m_age=3,m_year=3,lam=0):
    A,state,P,slices=additive_design(features,age_form,year_form,m_age,m_year)
    inverse=np.linalg.inv(A.T@A+lam*P)
    beta=inverse@A.T@response;S=A@inverse@A.T
    rss=float(np.sum((response-A@beta)**2));edf=float(np.trace(S))
    sigma2=rss/(len(response)-edf)
    covariance=sigma2*inverse@(A.T@A)@inverse
    return {"A":A,"state":state,"P":P,"slices":slices,"beta":beta,"edf":edf,
        "rss":rss,"cov":covariance,"lam":lam}

def additive_predict(fitted,features):
    return additive_design(features,state=fitted["state"])[0]@fitted["beta"]

# %% [markdown]
# ## 2. Compare omitted, linear, and nonlinear terms
# Fixed unpenalized nested spaces allow ordinary Gaussian F tests under their
# model assumptions. These p-values do not account for selecting a basis or
# smoothing parameter from the same outcomes. The original penalized-GAM
# ANOVA calculations require additional approximation and tuning caveats.

# %%
test_rows=[]
for term in ["year","age"]:
    models=[]
    for form in ["none","linear","natural"]:
        models.append(gaussian_additive(X_dev,y_dev,
            age_form=form if term=="age" else "natural",
            year_form=form if term=="year" else "natural"))
    for (reduced,full),comparison in zip(zip(models[:-1],models[1:]),["absent vs linear","linear vs nonlinear"]):
        difference=full["A"].shape[1]-reduced["A"].shape[1]
        df_error=len(y_dev)-full["A"].shape[1]
        statistic=((reduced["rss"]-full["rss"])/difference)/(full["rss"]/df_error)
        test_rows.append({"term":term,"comparison":comparison,"numerator_df":difference,
            "denominator_df":df_error,"F":statistic,"p":f_distribution.sf(statistic,difference,df_error)})
nested_table=pd.DataFrame(test_rows)
print(nested_table.round(5).to_string(index=False))

# %% [markdown]
# ## 3. Tune the complete Gaussian additive fit inside CV
# Fixed-basis alternatives mix linear/nonlinear terms. Penalized alternatives
# use more age basis functions and exact integrated squared-curvature blocks.
# A shared lambda grid is a prespecified restricted search, not every possible
# combination of two term penalties. Relearn knots and centering in each fold.

# %%
specifications=[{"kind":"fixed","age_form":a,"year_form":b,"m_age":3,"m_year":3,"lam":0.}
    for a in ["linear","natural"] for b in ["none","linear","natural"]]
specifications += [{"kind":"penalized","age_form":"natural","year_form":"natural","m_age":7,"m_year":3,"lam":float(lam)} for lam in np.logspace(-5,1,7)]
def fit_specification(spec,features,response):
    return gaussian_additive(features,response,**{k:v for k,v in spec.items() if k!="kind"})

cv_rows=[]
for index,spec in enumerate(specifications):
    oof=np.empty(len(y_dev))
    for train,valid in folds:
        fitted=fit_specification(spec,X_dev[train],y_dev[train])
        oof[valid]=additive_predict(fitted,X_dev[valid])
    cv_rows.append({"specification":index,**spec,"cv_mse":np.mean((y_dev-oof)**2)})
cv_table=pd.DataFrame(cv_rows)
selected_index=int(cv_table.sort_values(["cv_mse","specification"]).iloc[0].specification)
selected_spec=specifications[selected_index]
final_gaussian=fit_specification(selected_spec,X_dev,y_dev)
test_mse=float(np.mean((y[test_id]-additive_predict(final_gaussian,X[test_id]))**2))

# %% [markdown]
# ## 4. Plot identifiable component functions and check backfitting
# Display a prespecified fixed unpenalized natural/natural model. Its bands
# use centered component contrasts and the corresponding full covariance.
# They are pointwise model-based bands, not simultaneous/post-selection bands.

# %%
display=gaussian_additive(X_dev,y_dev)
blocks=[display["A"][:,sl] for sl in display["slices"]]
coefficients=[np.zeros(B.shape[1]) for B in blocks]
for iteration in range(2000):
    before=np.concatenate(coefficients)
    for j,B in enumerate(blocks):
        partial=y_dev-y_dev.mean()-sum((blocks[k]@coefficients[k] for k in range(3) if k!=j),np.zeros(len(y_dev)))
        coefficients[j]=np.linalg.lstsq(B,partial,rcond=None)[0]
    if np.max(abs(np.concatenate(coefficients)-before))<1e-10:break
backfit_prediction=y_dev.mean()+sum((B@b for B,b in zip(blocks,coefficients)),np.zeros(len(y_dev)))
backfit_difference=float(np.max(abs(backfit_prediction-display["A"]@display["beta"])))
assert backfit_difference<1e-7
fig,axes=plt.subplots(3,1,figsize=(7.2,9.4));component_rows=[]
for j,(values,label) in enumerate([(np.linspace(18,80,100),"Age"),(np.arange(2003,2010),"Year"),(np.arange(5),"Education")]):
    new=np.tile(X_dev.mean(axis=0),(len(values),1));new[:,j]=values
    A=additive_design(new,state=display["state"])[0]
    C=np.zeros_like(A);C[:,display["slices"][j]]=A[:,display["slices"][j]]
    effect=C@display["beta"];se=np.sqrt(np.einsum("ij,jk,ik->i",C,display["cov"],C))
    axes[j].errorbar(values,effect,yerr=1.96*se,color="#00695c",fmt="o" if j==2 else "-",capsize=2 if j==2 else 0)
    axes[j].axhline(0,color="#87999e",linestyle=":");axes[j].set(xlabel=label,ylabel="Centered effect on response")
    component_rows.extend({"term":label,"x":value,"effect":a,"se":b} for value,a,b in zip(values,effect,se))
fig.tight_layout();fig.savefig(OUT/"additive-components.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,4.2))
age_grid=np.linspace(18,80,150)
for lam in [1e-5,.01,10.]:
    fitted=gaussian_additive(X_dev,y_dev,m_age=7,lam=lam)
    new=np.tile(X_dev.mean(axis=0),(len(age_grid),1));new[:,0]=age_grid
    A=additive_design(new,state=fitted["state"])[0];sl=fitted["slices"][0]
    ax.plot(age_grid,A[:,sl]@fitted["beta"][sl],label=f"lambda={lam:g}; total edf={fitted['edf']:.1f}")
ax.set(xlabel="Age",ylabel="Centered age effect");ax.legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(OUT/"additive-smoothing.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)

# %% [markdown]
# ## 5. Tune a logistic additive model and freeze its choice
# Minimize Bernoulli negative log likelihood + (lambda/2)*sum curvature.
# Education effects are unpenalized in the primary models. All training folds
# must have both outcomes per category here; diagnose separation separately.

# %%
binary_rows=[];binary_lambdas=np.logspace(-4,0,5)
def fit_binary(features,response,lam):
    A,state,P,slices=additive_design(features,m_age=7)
    fit=logistic_fit(A,response,lam*P)
    return {**fit,"A":A,"state":state,"P":P,"slices":slices,"lam":lam}

for lam in binary_lambdas:
    oof_eta=np.empty(len(z_dev))
    for train,valid in folds:
        for level in range(5):
            subset=z_dev[train][X_dev[train,2]==level]
            assert 0<subset.sum()<len(subset),"Inspect sparse/separated cells before fitting"
        fitted=fit_binary(X_dev[train],z_dev[train],lam)
        oof_eta[valid]=additive_predict(fitted,X_dev[valid])
    binary_rows.append({"lambda":lam,"cv_log_loss":np.mean(np.logaddexp(0,oof_eta)-z_dev*oof_eta)})
binary_cv=pd.DataFrame(binary_rows)
binary_lambda=float(binary_cv.loc[binary_cv.cv_log_loss.idxmin(),'lambda'])
final_binary=fit_binary(X_dev,z_dev,binary_lambda)
test_eta=additive_predict(final_binary,X[test_id])
test_log_loss=float(np.mean(np.logaddexp(0,test_eta)-z[test_id]*test_eta))
# A fixed low-dimensional logistic model supplies illustrative Wald bands.
A,state,P,slices=additive_design(X_dev,year_form="linear")
binary_display={**logistic_fit(A,z_dev),"state":state,"slices":slices}
fig,axes=plt.subplots(3,1,figsize=(7.2,9.4))
for j,(values,label) in enumerate([(age_grid,"Age"),(np.arange(2003,2010),"Year"),(np.arange(5),"Education")]):
    new=np.tile(X_dev.mean(axis=0),(len(values),1));new[:,j]=values
    A=additive_design(new,state=state)[0];C=np.zeros_like(A);C[:,slices[j]]=A[:,slices[j]]
    effect=C@binary_display["beta"];se=np.sqrt(np.einsum("ij,jk,ik->i",C,binary_display["cov"],C))
    axes[j].errorbar(values,effect,yerr=1.96*se,fmt="o" if j==2 else "-",color="#00695c",capsize=2 if j==2 else 0)
    axes[j].set(xlabel=label,ylabel="Centered effect on log odds")
fig.tight_layout();fig.savefig(OUT/"logistic-additive-components.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)

# %% [markdown]
# ## 6. Diagnose empty event cells and distinguish probability averages
# Construct a SEPARATE illustration with zero events in level 0. Retaining
# all observations with a stated ridge penalty is one finite-fit response.
# Excluding a category, as in the original lab, changes the target population.

# %%
separated=z_dev.copy();separated[X_dev[:,2]==0]=0
separation_table=pd.DataFrame([{"education":level,"n":int(np.sum(X_dev[:,2]==level)),
    "events_original":int(z_dev[X_dev[:,2]==level].sum()),
    "events_separation_demo":int(separated[X_dev[:,2]==level].sum())} for level in range(5)])
A,st,_,_=additive_design(X_dev,year_form="linear")
ridge_penalty=.5*np.diag(np.r_[0.,np.ones(A.shape[1]-1)])
finite_separation_fit=logistic_fit(A,separated,ridge_penalty)
probability_rows=[]
for value in age_grid[::5]:
    new=X_dev.copy();new[:,0]=value
    A=additive_design(new,state=state)[0]
    logits=A@binary_display["beta"]
    probability_rows.append({"age":value,"inverse_link_of_mean_logit":expit(logits.mean()),
        "mean_inverse_link":expit(logits).mean()})
probability_table=pd.DataFrame(probability_rows)
fig,ax=plt.subplots(figsize=(7.2,4.2))
ax.plot(probability_table.age,probability_table.inverse_link_of_mean_logit,label="Inverse link of mean logit",color="#a85b1a")
ax.plot(probability_table.age,probability_table.mean_inverse_link,label="Mean of probabilities",color="#00695c")
ax.set(xlabel="Age",ylabel="P(synthetic response > 250)");ax.legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(OUT/"logistic-probability-averages.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)
for name,table in [("gaussian-cv",cv_table),("nested-tests",nested_table),("components",pd.DataFrame(component_rows)),
    ("binary-cv",binary_cv),("event-cells",separation_table),("probability-averages",probability_table)]:table.to_csv(OUT/f"{name}.csv",index=False)
pd.DataFrame({"age":age,"year":year,"education":education,"response":y,"high":z,
    "split":np.where(np.isin(np.arange(len(y)),dev_id),"development","test")}).to_csv(OUT/"observations.csv",index=False)
summary={"n_development":len(dev_id),"n_test":len(test_id),"selected_gaussian_specification":selected_index,
    "selected_gaussian_kind":selected_spec["kind"],"selected_cv_mse":float(cv_table.cv_mse.iloc[selected_index]),
    "test_mse":test_mse,"selected_logistic_lambda":binary_lambda,
    "selected_cv_log_loss":float(binary_cv.cv_log_loss.min()),"test_log_loss":test_log_loss,
    "backfit_max_difference":backfit_difference,"backfit_iterations":iteration+1,
    "display_total_edf":float(display['edf']),"separation_demo_ridge_max_gradient":float(np.max(abs(finite_separation_fit['gradient'])))}
(OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(json.dumps(summary,indent=2))
