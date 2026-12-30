# %% [markdown]
# # Regression splines, smoothing splines, and local regression
# MATH 318 · Chapter 7 · Activity H
#
# New synthetic inputs/responses. m counts INTERIOR knots. Natural splines
# use m+2 nodal basis functions including the constant direction. We implement
# the integrated squared-curvature penalty, not a coefficient-difference proxy.

# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, BSpline, make_smoothing_spline
from scipy.optimize import brentq
from sklearn.model_selection import KFold, train_test_split

OUT=Path("outputs/splines-local");OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.hashsalt":"math318-splines"})
rng=np.random.default_rng(7419)
x=np.linspace(.03,.97,100)
truth=1+np.sin(2*np.pi*x)+.6*x
y=truth+rng.normal(0,.24,len(x))
dev_id,test_id=train_test_split(np.arange(len(y)),test_size=25,random_state=73)
dev_id=np.sort(dev_id);x_dev,y_dev=x[dev_id],y[dev_id]
grid=np.linspace(-.1,1.1,240)

# %% [markdown]
# ## 1. Inspect truncated-power bases and continuity
# A linear hinge is continuous. A cubic hinge has continuous first/second
# derivatives but can change its third derivative at the knot.

# %%
def truncated_basis(values,knots,degree):
    values=np.asarray(values)
    return np.column_stack([values**j for j in range(degree+1)]+
        [np.maximum(values-knot,0)**degree for knot in knots])

knots=np.array([.35,.65])
for degree,beta in [(1,np.array([.5,.4,.9,-1.6])),(3,np.array([.9,.2,.3,-.1,-2.,3.]))]:
    B=truncated_basis(grid,knots,degree)
    fig,axes=plt.subplots(2,1,figsize=(7.2,5.8),sharex=True)
    axes[0].plot(grid,B@beta,color="#00695c");axes[0].set_ylabel("Fitted function")
    for j in range(1,B.shape[1]):axes[1].plot(grid,B[:,j],label=f"b{j}")
    for ax in axes:
        for knot in knots:ax.axvline(knot,color="#87999e",linestyle=":")
    axes[1].set(xlabel="x",ylabel="Basis function");axes[1].legend(frameon=False,ncol=3,fontsize=8)
    fig.tight_layout();fig.savefig(OUT/f"basis-degree-{degree}.svg",metadata={"Date":None})
    if plt.get_backend().lower()!="agg":plt.show()
    plt.close(fig)

# %% [markdown]
# ## 2. Fit ordinary and natural regression splines
# A natural interpolating basis is C2 inside its boundaries. SciPy's natural
# boundary condition alone does NOT force linear extrapolation; impose linear
# tails explicitly. Knots and boundaries are learned from training inputs.

# %%
def natural_basis(values,nodes):
    values=np.asarray(values);nodes=np.asarray(nodes)
    spline=CubicSpline(nodes,np.eye(len(nodes)),axis=0,bc_type="natural",extrapolate=False)
    result=spline(np.clip(values,nodes[0],nodes[-1]))
    result+=np.minimum(values-nodes[0],0)[:,None]*spline(nodes[0],1)
    result+=np.maximum(values-nodes[-1],0)[:,None]*spline(nodes[-1],1)
    return result

def regression_spline_fit(method,m,features,response):
    interior=np.quantile(features,np.arange(1,m+1)/(m+1))
    state=np.r_[features.min(),interior,features.max()]
    A=natural_basis(features,state) if method=="natural" else truncated_basis(features,interior,1 if method=="linear" else 3)
    beta=np.linalg.lstsq(A,response,rcond=None)[0]
    return state,beta

def regression_predict(method,state,beta,values):
    A=natural_basis(values,state) if method=="natural" else truncated_basis(values,state[1:-1],1 if method=="linear" else 3)
    return A@beta

state,beta=regression_spline_fit("cubic",3,x_dev,y_dev)
t=np.r_[np.repeat(state[0],4),state[1:-1],np.repeat(state[-1],4)]
bs=BSpline.design_matrix(x_dev,t,3).toarray()
bs_beta=np.linalg.lstsq(bs,y_dev,rcond=None)[0]
bs_difference=float(np.max(abs(bs@bs_beta-regression_predict("cubic",state,beta,x_dev))))
assert bs.shape[1]==7 and bs_difference<1e-8
fig,ax=plt.subplots(figsize=(7.2,4.2));ax.scatter(x_dev,y_dev,s=14,color="#87999e",alpha=.6)
for method,color in [("cubic","#a85b1a"),("natural","#00695c")]:
    st,b=regression_spline_fit(method,3,x_dev,y_dev)
    ax.plot(grid,regression_predict(method,st,b,grid),label=method+"; 3 interior knots",color=color)
ax.set(xlabel="x",ylabel="Fitted response");ax.legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(OUT/"regression-splines.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)
# Same 15 mean-model parameters: degree 14 versus m=13 natural spline.
poly=np.polynomial.Polynomial.fit(x_dev,y_dev,14)
ns_state,ns_beta=regression_spline_fit("natural",13,x_dev,y_dev)
fig,axes=plt.subplots(1,2,figsize=(9.2,4))
for ax,values,title in [(axes[0],np.linspace(x_dev.min(),x_dev.max(),200),"Within training range"),
                        (axes[1],grid,"Including extrapolation")]:
    ax.scatter(x_dev,y_dev,s=8,color="#87999e",alpha=.5)
    ax.plot(values,poly(values),color="#a85b1a",label="Degree 14")
    ax.plot(values,regression_predict("natural",ns_state,ns_beta,values),color="#00695c",label="Natural, 15 parameters")
    ax.set(xlabel="x",title=title)
axes[0].set_ylabel("Fitted response");axes[1].set_yscale("symlog",linthresh=2)
axes[1].set_ylabel("Response (symmetric log scale)");axes[1].legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(OUT/"equal-df-extrapolation.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)

# %% [markdown]
# ## 3. Construct the classical smoothing matrix
# For nodal values g on ordered distinct x, the curvature integral is g'Omega g.
# Q and R encode exact natural-cubic curvature. The affine null space is kept
# explicitly to avoid numerical loss of its two unpenalized directions.

# %%
def curvature_penalty(nodes):
    h=np.diff(nodes);n=len(nodes)
    Q=np.zeros((n,n-2))
    for j in range(n-2):Q[j:j+3,j]=[1/h[j],-1/h[j]-1/h[j+1],1/h[j+1]]
    R=np.diag((h[:-1]+h[1:])/3)
    R+=np.diag(h[1:-1]/6,1)+np.diag(h[1:-1]/6,-1)
    return Q@np.linalg.solve(R,Q.T)

def smoothing_setup(nodes):
    omega=curvature_penalty(nodes)
    orthogonal=np.linalg.qr(np.column_stack([np.ones(len(nodes)),nodes]),mode="complete")[0]
    null,complement=orthogonal[:,:2],orthogonal[:,2:]
    values,vectors=np.linalg.eigh(complement.T@omega@complement)
    assert values.min()>0
    return null,complement@vectors,values,omega

def smoothing_matrix(setup,lam):
    null,directions,values,_=setup
    return null@null.T+(directions/(1+lam*values))@directions.T

def smooth_predict(nodes,response,lam,values):
    S=smoothing_matrix(smoothing_setup(nodes),lam)
    return natural_basis(values,nodes)@(S@response)

setup=smoothing_setup(x_dev)
lambdas=np.logspace(-7,-1,25)
smoothing_rows=[];smoothing_predictions={}
for lam in lambdas:
    S=smoothing_matrix(setup,lam);fitted=S@y_dev
    deleted=(y_dev-fitted)/(1-np.diag(S))
    smoothing_predictions[lam]=fitted
    smoothing_rows.append({"lambda":lam,"edf":np.trace(S),"training_mse":np.mean((y_dev-fitted)**2),
        "loocv_rss":np.sum(deleted**2),"loocv_mse":np.mean(deleted**2),
        "gcv":np.mean((y_dev-fitted)**2)/(1-np.trace(S)/len(y_dev))**2})
smoothing_table=pd.DataFrame(smoothing_rows)
chosen=smoothing_table.loc[smoothing_table.loocv_mse.idxmin()]
selected_lambda=float(chosen['lambda'])
selected_S=smoothing_matrix(setup,selected_lambda)
shortcut=(y_dev-selected_S@y_dev)/(1-np.diag(selected_S))
explicit=np.empty(len(y_dev))
for i in range(len(y_dev)):
    keep=np.arange(len(y_dev))!=i
    explicit[i]=y_dev[i]-smooth_predict(x_dev[keep],y_dev[keep],selected_lambda,x_dev[i:i+1])[0]
loo_difference=float(np.max(abs(shortcut-explicit)))
assert loo_difference<1e-7
target_df=6.
lambda_df=float(np.exp(brentq(lambda loglam:np.trace(smoothing_matrix(setup,np.exp(loglam)))-target_df,-25,15)))
scipy_reference=make_smoothing_spline(x_dev,y_dev,lam=selected_lambda)
scipy_difference=float(np.max(abs(scipy_reference(x_dev)-selected_S@y_dev)))
assert scipy_difference<1e-7

# %% [markdown]
# ## 4. Choose roughness or effective degrees of freedom
# Primary procedure: choose lambda by LOOCV, refit on all development rows,
# freeze, and evaluate once. GCV is displayed separately and is not exact LOO.

# %%
test_prediction=natural_basis(x[test_id],x_dev)@(selected_S@y_dev)
test_mse=float(np.mean((y[test_id]-test_prediction)**2))
fig,ax=plt.subplots(figsize=(7.2,4.2));ax.scatter(x_dev,y_dev,s=13,color="#87999e",alpha=.6)
for lam,label in [(0.,"Interpolating limit"),(selected_lambda,"LOOCV choice"),(lambda_df,"Effective df = 6"),(1e4,"Near-linear limit")]:
    ax.plot(grid,smooth_predict(x_dev,y_dev,lam,grid),label=label)
ax.set(xlabel="x",ylabel="Fitted response");ax.legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(OUT/"smoothing-fits.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9.2,4))
axes[0].plot(smoothing_table['lambda'],smoothing_table.edf,color="#00695c")
axes[0].set(xscale="log",xlabel="Lambda",ylabel="Effective df = trace(S)")
axes[1].plot(smoothing_table.edf,smoothing_table.loocv_mse,label="Exact LOO",color="#00695c")
axes[1].plot(smoothing_table.edf,smoothing_table.gcv,label="GCV approximation",color="#a85b1a")
axes[1].set(xlabel="Effective df",ylabel="Development score");axes[1].legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(OUT/"smoothing-selection.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)

# %% [markdown]
# ## 5. Fit sliding weighted local lines and robust LOWESS
# At target x0, use the nearest floor(span*n) inputs and tricube weights.
# With robust_iters=0 this is linear in y. Residual bisquare reweighting makes
# robust LOWESS (the original lab's default it=3) nonlinear in y.

# %%
def local_weights(features,target,span):
    count=max(3,int(span*len(features)))
    distance=np.abs(features-target);bandwidth=np.partition(distance,count-1)[count-1]
    if bandwidth<=0:raise ValueError("Need distinct local inputs")
    return np.maximum(1-(distance/bandwidth)**3,0)**3

def local_linear(features,response,values,span,robust_iters=0):
    robust=np.ones(len(features))
    def fit_targets(targets):
        predictions=[]
        for target in targets:
            weights=local_weights(features,target,span)*robust
            A=np.column_stack([np.ones(len(features)),features-target])
            beta=np.linalg.lstsq(A*np.sqrt(weights[:,None]),response*np.sqrt(weights),rcond=None)[0]
            predictions.append(beta[0])
        return np.asarray(predictions)
    for _ in range(robust_iters):
        residual=response-fit_targets(features);scale=6*np.median(abs(residual))
        if scale<=np.finfo(float).eps:break
        robust=np.maximum(1-(residual/scale)**2,0)**2
    return fit_targets(values)

fig,ax=plt.subplots(figsize=(7.2,4.2));ax.scatter(x_dev,y_dev,s=13,color="#87999e",alpha=.5)
for span,it,label in [(.2,0,"Span .2"),(.5,0,"Span .5"),(.2,3,"Span .2; robust 3 iterations")]:
    ax.plot(grid,local_linear(x_dev,y_dev,grid,span,it),label=label)
ax.set(xlabel="x",ylabel="Local fit");ax.legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(OUT/"local-spans.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9.2,4));weight_rows=[]
for ax,target in zip(axes,[.25,.7]):
    weights=local_weights(x_dev,target,.4)
    A=np.column_stack([np.ones(len(x_dev)),x_dev-target])
    beta=np.linalg.lstsq(A*np.sqrt(weights[:,None]),y_dev*np.sqrt(weights),rcond=None)[0]
    ax.scatter(x_dev,y_dev,c=weights,cmap="Greens",s=22,edgecolor="#87999e",linewidth=.3)
    nearby=np.linspace(x_dev[weights>0].min(),x_dev[weights>0].max(),80)
    ax.plot(nearby,beta[0]+beta[1]*(nearby-target),color="#a85b1a")
    ax.axvline(target,color="#a85b1a",linestyle=":");ax.set(xlabel="x",title=f"Target x0={target}")
    weight_rows.extend({"target":target,"x":value,"weight":weight} for value,weight in zip(x_dev,weights))
axes[0].set_ylabel("Response");fig.tight_layout();fig.savefig(OUT/"local-windows.svg",metadata={"Date":None})
if plt.get_backend().lower()!="agg":plt.show()
plt.close(fig)

# %% [markdown]
# ## 6. Compare development-only alternatives and save
# These five-fold comparisons illustrate knot/span choices. They do not change
# the prespecified primary smoothing-spline choice after its test evaluation.

# %%
folds=list(KFold(5,shuffle=True,random_state=74).split(x_dev));cv_rows=[]
for method,size in [(method,m) for method in ["linear","cubic","natural"] for m in [2,4,6]]+[("local",.2),("local",.5),("local",.8)]:
    oof=np.empty(len(y_dev))
    for train,valid in folds:
        if method=="local":prediction=local_linear(x_dev[train],y_dev[train],x_dev[valid],size)
        else:
            state,beta=regression_spline_fit(method,int(size),x_dev[train],y_dev[train])
            prediction=regression_predict(method,state,beta,x_dev[valid])
        oof[valid]=prediction
    cv_rows.append({"method":method,"interior_knots_or_span":size,"cv_mse":np.mean((y_dev-oof)**2)})
cv_table=pd.DataFrame(cv_rows)
smoothing_table.to_csv(OUT/"smoothing-selection.csv",index=False);cv_table.to_csv(OUT/"alternatives-cv.csv",index=False)
pd.DataFrame(weight_rows).to_csv(OUT/"local-weights.csv",index=False)
pd.DataFrame({"x":x,"response":y,"known_mean":truth,"split":np.where(np.isin(np.arange(len(y)),dev_id),"development","test")}).to_csv(OUT/"observations.csv",index=False)
summary={"n_development":len(dev_id),"n_test":len(test_id),"selected_lambda":selected_lambda,
    "selected_edf":float(chosen.edf),"selected_loocv_mse":float(chosen.loocv_mse),"test_mse":test_mse,
    "lambda_for_df6":lambda_df,"loo_max_difference":loo_difference,"scipy_max_difference":scipy_difference,
    "bspline_span_max_difference":bs_difference}
(OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(json.dumps(summary,indent=2))
