"""Projection-size SVG figures from the companion's checked synthetic evidence."""
from __future__ import annotations
import ast
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"assets/slides";OUT.mkdir(parents=True,exist_ok=True)
INK,TEAL,OCHRE,MUTED="#17343c","#00695c","#a65c1b","#738b91"
plt.rcParams.update({"font.family":"Arial","font.size":17,"axes.labelsize":18,
    "xtick.labelsize":16,"ytick.labelsize":16,"legend.fontsize":15,
    "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":INK,
    "text.color":INK,"axes.edgecolor":MUTED,"svg.fonttype":"none","svg.hashsalt":"math318-slides"})

def read(folder,name):return pd.read_csv(ROOT/"data"/folder/f"{name}.csv")
def canvas():return plt.subplots(figsize=(10.5,4.8))
def save(fig,name):
    fig.tight_layout(pad=.6);fig.savefig(OUT/f"{name}.svg",metadata={"Date":None});plt.close(fig)

# Chapter 5.
d=read("resampling/cv-methods","cv-comparison");fig,ax=canvas()
for column,label,color,style in [("training_mse","Training",MUTED,":"),("cv5_mse","5-fold",TEAL,"-"),("cv10_mse","10-fold",OCHRE,"--"),("loocv_mse","LOO",INK,"-.")]:ax.plot(d.degree,d[column],style,color=color,label=label,linewidth=2.4)
ax.set(xlabel="Polynomial degree",ylabel="MSE",xticks=d.degree);ax.legend(frameon=False,ncol=4);save(fig,"cv-methods")
sampling=read("resampling/bootstrap-methods","sampling-alpha").alpha
bootstrap=read("resampling/bootstrap-methods","bootstrap-alpha").alpha
fig,axes=plt.subplots(1,2,figsize=(10.5,4.8),sharex=True,sharey=True)
for ax,values,label,color in zip(axes,[sampling,bootstrap],["New population samples","Bootstrap from one sample"],[MUTED,TEAL]):
    ax.hist(values,bins=26,color=color,alpha=.8,density=True);ax.axvline(.6,color=OCHRE,linewidth=2);ax.set(xlabel="Allocation estimate",title=label)
axes[0].set_ylabel("Density");save(fig,"allocation-distributions")
d=read("resampling/bootstrap-methods","bootstrap-coefficients");fig,ax=canvas();ax.hist(d.slope,bins=35,color=TEAL,alpha=.8);ax.axvline(d.slope.mean(),color=OCHRE,linewidth=2)
ax.set(xlabel="Pairs-bootstrap slope",ylabel="Replicates");save(fig,"bootstrap-slope")
d=read("resampling/bootstrap-methods","bootstrap-overlap");fig,ax=canvas()
ax.hist(d.training_mse,bins=30,color=MUTED,alpha=.6,label="Resample training")
ax.hist(d.oob_mse,bins=30,color=TEAL,alpha=.6,label="Omitted original rows")
ax.set(xlabel="MSE for one bootstrap-trained fit",ylabel="Replicates");ax.legend(frameon=False);save(fig,"bootstrap-errors")
d=read("resampling/prevalidation-permutation","group-permutation-null");summary=json.loads((ROOT/"data/resampling/prevalidation-permutation/summary.json").read_text())
fig,ax=canvas();ax.hist(d.statistic,bins=35,color=MUTED,alpha=.8);ax.axvline(summary['group_statistic'],color=OCHRE,linewidth=3,label="Observed statistic")
ax.set(xlabel="Absolute mean difference under shuffled labels",ylabel="Permutations");ax.legend(frameon=False);save(fig,"permutation-null")

# Chapter 6: exact subset cloud and checked paths.
obs=read("model-selection/subset-selection","observations");dev=obs[obs.split=="development"]
X=dev[[f"x{j}" for j in range(1,8)]].to_numpy();y=dev.y.to_numpy();sizes=[];rss=[]
for k in range(8):
    for columns in combinations(range(7),k):
        A=np.column_stack([np.ones(len(y)),X[:,columns]]);beta=np.linalg.lstsq(A,y,rcond=None)[0]
        sizes.append(k);rss.append(np.sum((y-A@beta)**2))
fig,ax=canvas();ax.scatter(sizes,rss,s=13,color="#c5d0cd",alpha=.8)
d=read("model-selection/subset-selection","subset-paths")
for method,color in [("best",TEAL),("forward",OCHRE),("backward","#78668d")]:
    tab=d[d.method==method].sort_values("k");ax.plot(tab.k,tab.rss,"o-",color=color,label=method,linewidth=2)
ax.set(xlabel="Predictor columns k",ylabel="Training RSS",xticks=range(8));ax.legend(frameon=False);save(fig,"subset-frontier")
d=read("model-selection/subset-selection","criteria")
for name,series,ylabel in [("criteria",[("cp","Cp",TEAL),("bic_error_scale","BIC, error scale",OCHRE)],"Penalized score"),("adjusted-r2",[("r2","Training R²",MUTED),("adjusted_r2","Adjusted R²",TEAL)],"R² measure")]:
    fig,ax=canvas()
    for col,label,color in series:ax.plot(d.k,d[col],"o-",color=color,label=label,linewidth=2)
    ax.set(xlabel="Predictor columns k",ylabel=ylabel,xticks=range(8));ax.legend(frameon=False);save(fig,name)
d=read("model-selection/subset-selection","subset-cv");fig,ax=canvas()
for method,color in [("best",TEAL),("forward",OCHRE),("backward","#78668d")]:
    tab=d[d.method==method];ax.plot(tab.k,tab.cv_mse,"o-",label=method,color=color)
tab=d[d.method=="best"];ax.plot(tab.k,tab.training_mse,":",color=MUTED,label="Best training")
ax.set(xlabel="Predictor columns k",ylabel="MSE",xticks=range(8));ax.legend(frameon=False,ncol=2);save(fig,"subset-cv")
coefs=read("model-selection/regularization-methods","coefficient-paths")
scores=read("model-selection/regularization-methods","penalty-cv")
obs=read("model-selection/regularization-methods","observations");dev=obs[obs.split=="development"]
Z=dev[[f"x{j}" for j in range(1,8)]].to_numpy();Z=(Z-Z.mean(axis=0))/Z.std(axis=0)
ols=np.linalg.lstsq(Z,dev.y-dev.y.mean(),rcond=None)[0]
for method,order in [("Ridge",2),("Lasso",1)]:
    tab=coefs[coefs.method==method];B=tab[[f"x{j}" for j in range(1,8)]].to_numpy()
    ratio=np.linalg.norm(B,ord=order,axis=1)/np.linalg.norm(ols,ord=order)
    for abscissa,axis_name,label in [(tab.lambda_math,"lambda","λ in RSS + λ penalty"),(ratio,"norm",f"Relative L{order} norm")]:
        fig,ax=canvas()
        for j in range(7):ax.plot(abscissa,B[:,j],label=f"x{j+1}",linewidth=2)
        if axis_name=="lambda":ax.set_xscale("log")
        ax.set(xlabel=label,ylabel="Standardized slope");ax.legend(frameon=False,ncol=4,fontsize=15);save(fig,f"{method.lower()}-{axis_name}")
    tab=scores[scores.method==method];fig,ax=canvas();ax.plot(tab.lambda_math,tab.cv_mse,color=TEAL,linewidth=2.5)
    chosen=tab.loc[tab.cv_mse.idxmin()];ax.axvline(chosen.lambda_math,color=OCHRE,linestyle="--",label="Minimum CV")
    ax.set(xscale="log",xlabel="λ in RSS + λ penalty",ylabel="CV MSE");ax.legend(frameon=False);save(fig,f"{method.lower()}-cv")
A=np.array([[1.,.35],[.35,1.]]);center=np.array([2.,.65])
def ridge_point(lam):return np.linalg.solve(A+lam*np.eye(2),A@center)
lam=brentq(lambda v:np.linalg.norm(ridge_point(v))-1,0,100)
xx,yy=np.meshgrid(np.linspace(-.6,2.5,250),np.linspace(-1.2,1.8,250));delta=np.stack([xx-center[0],yy-center[1]],axis=-1)
loss=np.einsum('...i,ij,...j->...',delta,A,delta)
for method,contact in [("ridge",ridge_point(lam)),("lasso",np.array([1.,0.]))]:
    fig,ax=plt.subplots(figsize=(7.5,4.8));level=(contact-center)@A@(contact-center)
    ax.contour(xx,yy,loss,levels=[level,level+.6,level+1.4],colors=OCHRE)
    if method=="ridge":
        angle=np.linspace(0,2*np.pi,300);ax.fill(np.cos(angle),np.sin(angle),color="#c3dbcd",alpha=.8)
    else:ax.fill([1,0,-1,0],[0,1,0,-1],color="#c3dbcd",alpha=.8)
    ax.scatter(*center,marker="x",s=90,color=OCHRE,label="OLS");ax.scatter(*contact,marker="*",s=180,color=TEAL,label="Constrained fit")
    ax.set(xlabel="Coefficient 1",ylabel="Coefficient 2",aspect="equal");ax.legend(frameon=False,loc="upper left");save(fig,f"{method}-geometry")
risk=read("model-selection/regularization-methods","bias-variance")
for scenario in ["dense","sparse"]:
    for method in ["Ridge","Lasso"]:
        d=risk[(risk.scenario==scenario)&(risk.method==method)];fig,ax=canvas()
        for col,label,color in [("squared_bias","Squared bias",INK),("variance","Variance",TEAL),("simulation_mse","Response MSE",OCHRE)]:ax.plot(d.lambda_math,d[col],color=color,label=label,linewidth=2.5)
        ax.axhline(1,color=MUTED,linestyle=":",label="Noise variance")
        ax.set(xscale="log",xlabel="λ",ylabel="Conditional simulation risk");ax.legend(frameon=False,ncol=2);save(fig,f"{scenario}-{method.lower()}-risk")
    fig,ax=canvas()
    for method,style in [("Ridge","--"),("Lasso","-")]:
        d=risk[(risk.scenario==scenario)&(risk.method==method)]
        for col,label,color in [("squared_bias","bias²",INK),("variance","variance",TEAL),("simulation_mse","MSE",OCHRE)]:ax.plot(d.mean_training_r2,d[col],linestyle=style,color=color,label=method+" "+label,linewidth=2)
    ax.set(xlabel="Mean training R²",ylabel="Conditional risk");ax.legend(frameon=False,ncol=2,fontsize=14);save(fig,f"{scenario}-common-r2")
    d=read("model-selection/regularization-methods","pcr-bias-variance");d=d[d.scenario==scenario];fig,ax=canvas()
    for col,label,color in [("squared_bias","Squared bias",INK),("variance","Variance",TEAL),("simulation_mse","Response MSE",OCHRE)]:ax.plot(d.components,d[col],color=color,label=label,linewidth=2.5)
    ax.axhline(1,color=MUTED,linestyle=":");ax.set(xlabel="PCR components M",ylabel="Conditional risk");ax.legend(frameon=False);save(fig,f"{scenario}-pcr-risk")
d=read("model-selection/component-regression","component-cv");fig,ax=canvas()
for method,color in [("PCR",OCHRE),("PLS",TEAL)]:
    tab=d[d.method==method];ax.plot(tab.components,tab.cv_mse,"o-",color=color,label=method)
ax.set(xlabel="Components M",ylabel="CV MSE",xticks=range(7));ax.legend(frameon=False);save(fig,"component-cv")
d=read("model-selection/component-regression","component-coefficients")
for method in ["PCR","PLS"]:
    tab=d[d.method==method];fig,ax=canvas()
    for j in range(1,7):ax.plot(tab.components,tab[f"x{j}"],label=f"x{j}",linewidth=2)
    ax.set(xlabel="Components M",ylabel="Standardized slope",xticks=range(7));ax.legend(frameon=False,ncol=3);save(fig,method.lower()+"-components")
rng=np.random.default_rng(31866);pop=rng.normal(40,10,100);ad=.5*pop+rng.normal(0,2,100)
raw=np.column_stack([pop,ad]);Z=(raw-raw.mean(axis=0))/raw.std(axis=0);_,_,V=np.linalg.svd(Z,full_matrices=False)
if V[0].sum()<0:V[0]*=-1
scores=Z@V.T
fig,axes=plt.subplots(1,2,figsize=(10.5,4.8));axes[0].scatter(*Z.T,color=TEAL,s=18,alpha=.6)
for j in range(20):
    projection=scores[j,0]*V[0];axes[0].plot([Z[j,0],projection[0]],[Z[j,1],projection[1]],color=MUTED,linewidth=.8)
for j,color in [(0,OCHRE),(1,INK)]:axes[0].plot([-3*V[j,0],3*V[j,0]],[-3*V[j,1],3*V[j,1]],color=color,label=f"PC{j+1}")
axes[0].set(xlabel="Standardized population",ylabel="Standardized advertising",aspect="equal");axes[0].legend(frameon=False,fontsize=14)
axes[1].scatter(*scores.T,color=TEAL,s=18,alpha=.6);axes[1].set(xlabel="PC1 score",ylabel="PC2 score",aspect="equal",ylim=(-3,3));save(fig,"pca-geometry")
for j in [0,1]:
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
    for ax,values,label in zip(axes,[pop,ad],["Population","Advertising"]):ax.scatter(scores[:,j],values,s=20,color=TEAL,alpha=.7);ax.set(xlabel=f"PC{j+1} score",ylabel=label)
    save(fig,f"pca-score-{j+1}")
d=read("model-selection/component-regression","low-variance-signal");fig,ax=canvas();positions=np.arange(2)
ax.bar(positions-.18,d.x_variance_fraction,.36,color=MUTED,label="Fraction of X variance")
ax.bar(positions+.18,d.squared_correlation_with_y,.36,color=TEAL,label="Squared correlation with y")
ax.set(xticks=positions,xticklabels=["PC1","PC2"],ylabel="Fraction",ylim=(0,1.1));ax.legend(frameon=False);save(fig,"pca-response")

# Chapter 7. Use verified own functions without rerunning whole experiments.
namespace={"np":np,"CubicSpline":CubicSpline,"expit":expit}
for stem,names in [("splines_local",["truncated_basis","natural_basis","regression_spline_fit","regression_predict","curvature_penalty","smoothing_setup","smoothing_matrix","smooth_predict","local_weights","local_linear"]),("additive_models",["logistic_fit","additive_design"])]:
    source=(ROOT/"code"/f"{stem}.py").read_text();tree=ast.parse(source)
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:exec(compile(ast.Module(body=[node],type_ignores=[]),str(ROOT/"code"/f"{stem}.py"),'exec'),namespace)
from scipy.linalg import block_diag
namespace["block_diag"]=block_diag
poly=read("nonlinearity/polynomial-steps","intervals");obs=read("nonlinearity/polynomial-steps","observations");dev=obs[obs.split=="development"]
fig,ax=canvas();ax.fill_between(poly.age,poly.prediction_lower,poly.prediction_upper,color="#e8e2cf",label="Prediction interval")
ax.fill_between(poly.age,poly.mean_lower,poly.mean_upper,color="#b9d6c8",label="Mean interval")
ax.scatter(dev.age,dev.response,s=17,color=MUTED,alpha=.5,zorder=3);ax.plot(poly.age,poly['mean'],color=TEAL,linewidth=2.5)
ax.set(xlabel="Synthetic age",ylabel="Synthetic wage-like response");ax.legend(frameon=False,fontsize=15);save(fig,"polynomial-intervals")
d=read("nonlinearity/polynomial-steps","logistic");fig,ax=canvas();ax.fill_between(d.age,d.lower,d.upper,color="#b9d6c8");ax.plot(d.age,d.probability,color=TEAL,linewidth=2.5)
ax.scatter(dev.age,np.where(dev.high==1,.99,.01),marker="|",s=35,color=MUTED,alpha=.6)
ax.set(xlabel="Synthetic age",ylabel="P(response > 250)",ylim=(0,1));save(fig,"polynomial-logistic")
bins=read("nonlinearity/polynomial-steps","bins");grid=np.linspace(18,80,250);labels=np.searchsorted([35,50,65],grid,side="right")
fig,ax=canvas();ax.scatter(dev.age,dev.response,s=17,color=MUTED,alpha=.5);ax.plot(grid,bins['mean'].to_numpy()[labels],color=TEAL,linewidth=2.5)
for knot in [35,50,65]:ax.axvline(knot,color=OCHRE,linestyle=":")
ax.set(xlabel="Synthetic age",ylabel="Fitted bin mean");save(fig,"step-functions")
xgrid=np.linspace(0,1,250);base=.4+.2*xgrid-.7*xgrid**2+.6*xgrid**3
fig,axes=plt.subplots(2,2,figsize=(10.5,5.8))
for ax,values,title in zip(axes.flat,[base+.3*(xgrid>=.5),base+.8*np.maximum(xgrid-.5,0),base+8*np.maximum(xgrid-.5,0)**3,.4+.5*xgrid+.7*np.maximum(xgrid-.5,0)],["Independent pieces","Continuous pieces","C² cubic spline","Continuous linear spline"]):
    ax.plot(xgrid,values,color=TEAL,linewidth=2.5);ax.axvline(.5,color=MUTED,linestyle=":");ax.set(title=title,xlabel="x",ylabel="f(x)")
save(fig,"continuity")
for degree,beta in [(1,[.5,.4,.9,-1.6]),(3,[.9,.2,.3,-.1,-2.,3.])]:
    B=namespace['truncated_basis'](xgrid,[.35,.65],degree);fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
    axes[0].plot(xgrid,B@beta,color=TEAL,linewidth=2.5);axes[0].set(xlabel="x",ylabel="f(x)")
    for j in range(1,B.shape[1]):axes[1].plot(xgrid,B[:,j],label=f"b{j}",linewidth=2)
    axes[1].set(xlabel="x",ylabel="Basis value");axes[1].legend(frameon=False,ncol=2,fontsize=14);save(fig,f"basis-{degree}")
obs=read("nonlinearity/splines-local","observations");dev=obs[obs.split=="development"].sort_values("x");x,y=dev.x.to_numpy(),dev.response.to_numpy();grid=np.linspace(-.1,1.1,250)
fig,ax=canvas();ax.scatter(x,y,s=20,color=MUTED,alpha=.6)
for method,color in [("cubic",OCHRE),("natural",TEAL)]:
    state,beta=namespace['regression_spline_fit'](method,3,x,y);ax.plot(grid,namespace['regression_predict'](method,state,beta,grid),color=color,label=method,linewidth=2.5)
ax.set(xlabel="x",ylabel="Fitted response");ax.legend(frameon=False);save(fig,"natural-cubic")
state,beta=namespace['regression_spline_fit']("natural",13,x,y);poly=np.polynomial.Polynomial.fit(x,y,14)
fig,ax=canvas();ax.plot(grid,poly(grid),color=OCHRE,label="Degree 14",linewidth=2);ax.plot(grid,namespace['regression_predict']('natural',state,beta,grid),color=TEAL,label="Natural, 15 parameters",linewidth=2.5)
ax.scatter(x,y,s=15,color=MUTED,alpha=.5);ax.set(xlabel="x",ylabel="Response (symmetric log)",yscale="symlog");ax.legend(frameon=False);save(fig,"equal-df")
s=json.loads((ROOT/"data/nonlinearity/splines-local/summary.json").read_text());fig,ax=canvas();ax.scatter(x,y,s=18,color=MUTED,alpha=.5)
for lam,label in [(0.,"Interpolating limit"),(s['selected_lambda'],"LOOCV choice"),(s['lambda_for_df6'],"Total df = 6"),(1e4,"Linear limit")]:ax.plot(grid,namespace['smooth_predict'](x,y,lam,grid),label=label,linewidth=2)
ax.set(xlabel="x",ylabel="Fitted response");ax.legend(frameon=False,ncol=2,fontsize=14);save(fig,"smoothing-fits")
d=read("nonlinearity/splines-local","smoothing-selection")
fig,ax=canvas();ax.plot(d['lambda'],d.edf,color=TEAL,linewidth=2.5);ax.set(xscale="log",xlabel="λ",ylabel="Effective df = trace(S)");save(fig,"smoothing-edf")
fig,ax=canvas();ax.plot(d.edf,d.loocv_mse,color=TEAL,label="Exact LOO",linewidth=2.5);ax.plot(d.edf,d.gcv,color=OCHRE,label="GCV",linewidth=2.5)
ax.set(xlabel="Effective df",ylabel="Development score");ax.legend(frameon=False);save(fig,"smoothing-cv")
fig,ax=canvas();ax.scatter(x,y,s=18,color=MUTED,alpha=.5)
for span,color in [(.2,OCHRE),(.5,TEAL)]:ax.plot(grid,namespace['local_linear'](x,y,grid,span),label=f"Span {span}",color=color,linewidth=2.5)
ax.set(xlabel="x",ylabel="Local fitted response");ax.legend(frameon=False);save(fig,"local-spans")
for target in [.25,.7]:
    w=namespace['local_weights'](x,target,.4);A=np.column_stack([np.ones(len(x)),x-target]);beta=np.linalg.lstsq(A*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0]
    fig,ax=canvas();ax.scatter(x,y,c=w,cmap="Greens",s=40,edgecolor=MUTED,linewidth=.4)
    nearby=np.linspace(x[w>0].min(),x[w>0].max(),100);ax.plot(nearby,beta[0]+beta[1]*(nearby-target),color=OCHRE,linewidth=3);ax.axvline(target,color=OCHRE,linestyle=":")
    ax.set(xlabel="x",ylabel="Response");save(fig,f"local-window-{int(100*target)}")
d=read("nonlinearity/additive-models","components")
for term in ['Age','Year','Education']:
    tab=d[d.term==term];fig,ax=canvas()
    if term=='Education':ax.errorbar(tab.x,tab.effect,yerr=1.96*tab.se,fmt='o',color=TEAL,capsize=6,markersize=9);ax.set_xticks(range(5))
    else:ax.fill_between(tab.x,tab.effect-1.96*tab.se,tab.effect+1.96*tab.se,color="#b9d6c8");ax.plot(tab.x,tab.effect,color=TEAL,linewidth=2.5)
    ax.axhline(0,color=MUTED,linestyle=":");ax.set(xlabel=term,ylabel="Centered effect on response");save(fig,'gam-'+term.lower())
obs=read('nonlinearity/additive-models','observations');dev=obs[obs.split=='development'];X=dev[['age','year','education']].to_numpy();z=dev.high.to_numpy()
A,state,P,slices=namespace['additive_design'](X,year_form='linear');fit=namespace['logistic_fit'](A,z)
for j,(values,label) in enumerate([(np.linspace(18,80,120),'Age'),(np.arange(2003,2010),'Year'),(np.arange(5),'Education')]):
    new=np.tile(X.mean(axis=0),(len(values),1));new[:,j]=values;B=namespace['additive_design'](new,state=state)[0];C=np.zeros_like(B);C[:,slices[j]]=B[:,slices[j]]
    effect=C@fit['beta'];se=np.sqrt(np.einsum('ij,jk,ik->i',C,fit['cov'],C));fig,ax=canvas()
    if j==2:ax.errorbar(values,effect,yerr=1.96*se,fmt='o',color=TEAL,capsize=6,markersize=9);ax.set_xticks(range(5))
    else:ax.fill_between(values,effect-1.96*se,effect+1.96*se,color="#b9d6c8");ax.plot(values,effect,color=TEAL,linewidth=2.5)
    ax.axhline(0,color=MUTED,linestyle=":");ax.set(xlabel=label,ylabel="Centered effect on log odds");save(fig,'logistic-gam-'+label.lower())
d=risk[(risk.scenario=="dense")&(risk.method=="Ridge")]
fig,ax=canvas()
for col,label,color in [("squared_bias","Squared bias",INK),("variance","Variance",TEAL),("simulation_mse","Response MSE",OCHRE)]:ax.plot(d.mean_relative_norm,d[col],color=color,label=label,linewidth=2.5)
ax.axhline(1,color=MUTED,linestyle=":");ax.set(xlabel="Mean relative L2 coefficient norm",ylabel="Conditional risk");ax.legend(frameon=False);save(fig,"ridge-risk-norm")
d=read("model-selection/regularization-methods","penalty-cv");d=d[d.method=="Lasso"];fig,ax=canvas();ratio=d.l1_norm/np.linalg.norm(ols,ord=1)
ax.plot(ratio,d.cv_mse,color=TEAL,linewidth=2.5);idx=d.cv_mse.idxmin();ax.axvline(ratio.loc[idx],color=OCHRE,linestyle="--",label="Minimum CV")
ax.set(xlabel="Relative L1 coefficient norm",ylabel="CV MSE");ax.legend(frameon=False);save(fig,"lasso-cv-norm")
# Final pedagogical refinements share the checked functions above. Source-data
# exhibits are separate intact vector excerpts, never synthetic reconstructions.
from slide_figure_revisions import build_revisions
build_revisions(namespace)
print(f"Built {len(list(OUT.glob('*.svg')))} generated SVG figures; source excerpts are in slides/source/.")
