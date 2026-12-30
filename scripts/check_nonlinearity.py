"""Independent mathematical and information-use checks for Chapter 7."""
from __future__ import annotations
import contextlib,io,json,os,runpy,tempfile
from pathlib import Path
os.environ.setdefault("MPLBACKEND","Agg")
import nbformat
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline,make_smoothing_spline
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.special import expit
from build_materials import ROOT,source_cells
from build_nonlinearity import ACTIVITIES

def optimized_logistic(A,y,P):
    def fun(beta):
        eta=A@beta
        return np.sum(np.logaddexp(0,eta)-y*eta)+.5*beta@P@beta
    def jac(beta):return A.T@(expit(A@beta)-y)+P@beta
    result=minimize(fun,np.zeros(A.shape[1]),jac=jac,method="BFGS",
        options={"gtol":1e-8,"maxiter":3000})
    assert np.max(abs(jac(result.x)))<2e-6,(result.message,np.max(abs(jac(result.x))))
    return result.x

def independent_natural(train,response,targets,m):
    a,b=train.min(),train.max();knots=np.quantile(train,np.arange(1,m+1)/(m+1))
    def raw(values,derivative=0):
        values=np.asarray(values)
        if derivative==0:return np.column_stack([np.ones(len(values)),values,values**2,values**3,*[np.maximum(values-k,0)**3 for k in knots]])
        if derivative==1:return np.column_stack([np.zeros(len(values)),np.ones(len(values)),2*values,3*values**2,*[3*np.maximum(values-k,0)**2 for k in knots]])
        return np.column_stack([np.zeros(len(values)),np.zeros(len(values)),2*np.ones(len(values)),6*values,*[6*np.maximum(values-k,0) for k in knots]])
    C=null_space(raw(np.array([a,b]),2))
    beta=np.linalg.lstsq(raw(train)@C,response,rcond=None)[0]
    clipped=np.clip(targets,a,b)
    new=raw(clipped)+(targets-clipped)[:,None]*raw(clipped,1)
    return new@C@beta

def main():
    runs={};old_cwd=Path.cwd()
    for stem,slug in ACTIVITIES:
        source=ROOT/"code"/f"{stem}.py"
        nb=nbformat.read(ROOT/"notebooks"/f"{slug}.ipynb",as_version=4);nbformat.validate(nb)
        assert [(c.cell_type,c.source) for c in nb.cells]==[(c.cell_type,c.source) for c in source_cells(source)]
        assert all(c.execution_count is not None for c in nb.cells if c.cell_type=="code")
        assert not any(o.output_type=="error" for c in nb.cells if c.cell_type=="code" for o in c.outputs)
        assert not any(t in json.dumps(nb) for t in ["/Users/","/var/folders/","FutureWarning","ConvergenceWarning"])
        with tempfile.TemporaryDirectory(prefix="math318-ch7-check-") as folder:
            try:
                os.chdir(folder)
                with contextlib.redirect_stdout(io.StringIO()):runs[slug]=runpy.run_path(str(source))
            finally:os.chdir(old_cwd)
            generated=Path(folder)/"outputs"/slug
            for published in (ROOT/"data/nonlinearity"/slug).glob("*.csv"):
                pd.testing.assert_frame_equal(pd.read_csv(generated/published.name),pd.read_csv(published),
                    check_exact=False,rtol=1e-9,atol=1e-11)
            fresh=json.loads((generated/"summary.json").read_text());published=json.loads((ROOT/"data/nonlinearity"/slug/"summary.json").read_text())
            for key,value in fresh.items():
                if isinstance(value,(int,float)):assert np.isclose(value,published[key],rtol=1e-9,atol=1e-11),(slug,key)
                else:assert value==published[key],(slug,key)
        assert not set(runs[slug]["dev_id"])&set(runs[slug]["test_id"])

    g=runs["polynomial-steps"];x,y=g["x_dev"],g["y_dev"]
    Q=g["Q4"];np.testing.assert_allclose(Q.T@Q,np.eye(5),atol=1e-12)
    raw=np.polynomial.Polynomial.fit(x,y,4)
    np.testing.assert_allclose(raw(g["grid"]),g["mean4"],atol=1e-9)
    expected_se=np.sqrt(np.sum(g["A0"]**2,axis=1)*g["fit4"]["sigma2"])
    np.testing.assert_allclose(expected_se,g["mean_se"],atol=1e-10)
    assert np.all(g["prediction_se"]>g["mean_se"])
    tab=g["anova_table"]
    np.testing.assert_allclose(tab.F_pairwise,tab.t_squared_pairwise,atol=1e-10)
    unadjusted=tab[~tab.education_adjusted]
    np.testing.assert_allclose(unadjusted.F_common_full,unadjusted.t_squared_common_full,atol=1e-10)
    independent_beta=optimized_logistic(Q,g["z_dev"],np.zeros((5,5)))
    np.testing.assert_allclose(Q@independent_beta,Q@g["logit4"]["beta"],atol=2e-6)
    assert np.all((g["logit_table"].lower>=0)&(g["logit_table"].upper<=1))
    # Recompute all candidate CV predictions independently, learning quantiles
    # or polynomial coordinates from training rows rather than the full sample.
    for method,size in g["candidates"]:
        expected=np.empty(len(y))
        for train,valid in g["folds"]:
            if method=="polynomial":expected[valid]=np.polynomial.Polynomial.fit(x[train],y[train],size)(x[valid])
            else:
                cuts=np.quantile(x[train],np.arange(1,size)/size)
                train_labels=np.searchsorted(cuts,x[train],side="right")
                means=np.array([y[train][train_labels==j].mean() for j in range(size)])
                expected[valid]=means[np.searchsorted(cuts,x[valid],side="right")]
        np.testing.assert_allclose(expected,g["oof_predictions"][(method,size)],atol=1e-8)
    labels=np.digitize(x,g["cuts"],right=False)
    np.testing.assert_allclose([y[labels==j].mean() for j in range(4)],g["step_fit"]["beta"])

    h=runs["splines-local"];x,y=h["x_dev"],h["y_dev"]
    omega=h["curvature_penalty"](x)
    np.testing.assert_allclose(omega@np.column_stack([np.ones(len(x)),x]),0,atol=2e-8)
    # Gaussian quadrature independently integrates squared second derivatives.
    values=np.random.default_rng(7421).normal(size=len(x));spline=CubicSpline(x,values,bc_type="natural")
    locations,weights=np.polynomial.legendre.leggauss(3)
    nodes=(x[:-1,None]+x[1:,None])/2+np.diff(x)[:,None]*locations/2
    integral=np.sum(np.diff(x)[:,None]*weights*spline(nodes,2)**2/2)
    assert np.isclose(integral,values@omega@values,rtol=1e-10)
    for lam in [1e-6,h["selected_lambda"],.1]:
        S=h["smoothing_matrix"](h["setup"],lam)
        np.testing.assert_allclose(S@y,make_smoothing_spline(x,y,lam=lam)(x),atol=1e-7)
        np.testing.assert_allclose(S@np.column_stack([np.ones(len(x)),x]),np.column_stack([np.ones(len(x)),x]),atol=1e-9)
        eigen=np.linalg.eigvalsh(S);assert eigen.min()>0 and eigen.max()<1+1e-9
    np.testing.assert_allclose(h["smoothing_matrix"](h["setup"],0),np.eye(len(x)),atol=1e-12)
    line=np.polynomial.Polynomial.fit(x,y,1)(x)
    np.testing.assert_allclose(h["smoothing_matrix"](h["setup"],1e8)@y,line,atol=1e-7)
    assert np.isclose(np.trace(h["smoothing_matrix"](h["setup"],h["lambda_df"])),6)
    independent_deleted=[]
    for i in range(len(x)):
        keep=np.arange(len(x))!=i;sp=make_smoothing_spline(x[keep],y[keep],lam=h["selected_lambda"])
        a,b=x[keep].min(),x[keep].max();target=np.clip(x[i],a,b)
        independent_deleted.append(y[i]-sp(target)-(x[i]-target)*sp(target,1))
    np.testing.assert_allclose(independent_deleted,h["shortcut"],atol=1e-7)
    assert np.all(np.diff(h["smoothing_table"].edf)<0)
    for m in [2,4,6,13]:
        state,beta=h["regression_spline_fit"]("natural",m,x,y)
        actual=h["regression_predict"]("natural",state,beta,h["grid"])
        np.testing.assert_allclose(actual,independent_natural(x,y,h["grid"],m),atol=2e-7)
        assert np.linalg.matrix_rank(h["natural_basis"](x,state))==m+2
        for outside in [state[0]-np.array([.3,.2,.1]),state[-1]+np.array([.1,.2,.3])]:
            np.testing.assert_allclose(np.diff(h["regression_predict"]("natural",state,beta,outside),n=2),0,atol=1e-9)
    # Independent weighted-moment formula checks local WLS predictions.
    for span in [.2,.5]:
        predictions=[]
        for target in [.05,.27,.63,.95]:
            distance=np.abs(x-target);bandwidth=np.sort(distance)[max(3,int(span*len(x)))-1]
            w=np.maximum(1-(distance/bandwidth)**3,0)**3;dx=x-target
            s0,s1,s2=w.sum(),w@dx,w@(dx**2);t0,t1=w@y,w@(dx*y)
            predictions.append((s2*t0-s1*t1)/(s0*s2-s1*s1))
        np.testing.assert_allclose(predictions,h["local_linear"](x,y,np.array([.05,.27,.63,.95]),span),atol=1e-9)
        np.testing.assert_allclose(h["local_linear"](x,2+3*x,h["grid"],span,3),2+3*h["grid"],atol=1e-9)

    a=runs["additive-models"];X,y=a["X_dev"],a["y_dev"]
    display=a["display"];A=display["A"]
    np.testing.assert_allclose(A[:,1:].mean(axis=0),0,atol=1e-12)
    np.testing.assert_allclose(A@display["beta"],np.linalg.lstsq(A,y,rcond=None)[0]@A.T,atol=1e-8)
    assert np.isclose(display["beta"][0],y.mean()) and a["backfit_difference"]<1e-7
    # Augmented least squares independently verifies every Gaussian CV score.
    for index,spec in enumerate(a["specifications"]):
        oof=np.empty(len(y))
        for train,valid in a["folds"]:
            fit=a["fit_specification"](spec,X[train],y[train])
            eigen,vectors=np.linalg.eigh(spec['lam']*fit['P'])
            root=np.sqrt(np.maximum(eigen,0))[:,None]*vectors.T
            beta=np.linalg.lstsq(np.vstack([fit['A'],root]),np.r_[y[train],np.zeros(len(eigen))],rcond=None)[0]
            new=a["additive_design"](X[valid],state=fit['state'])[0];oof[valid]=new@beta
            np.testing.assert_allclose(fit['A'][:,1:].mean(axis=0),0,atol=1e-12)
            for j,term in enumerate(fit['state']['terms']):
                if term['nodes'] is not None:
                    origin,unit=(18,62) if j==0 else (2003,6)
                    assert np.isclose(term['nodes'][0],(X[train,j].min()-origin)/unit)
        assert np.isclose(np.mean((y-oof)**2),a["cv_table"].cv_mse.iloc[index],rtol=1e-8)
    fit=a['final_binary'];reference=optimized_logistic(fit['A'],a['z_dev'],fit['lam']*fit['P'])
    np.testing.assert_allclose(fit['A']@reference,fit['A']@fit['beta'],atol=2e-5)
    assert np.max(abs(fit['gradient']))<1e-6
    assert np.isfinite(a['finite_separation_fit']['beta']).all()
    # Each omitted row's outcome is excluded while learning its components.
    train,valid=a['folds'][0];changed=y.copy();changed[valid[0]]+=1e5
    fit1=a['gaussian_additive'](X[train],y[train]);fit2=a['gaussian_additive'](X[train],changed[train])
    np.testing.assert_allclose(a['additive_predict'](fit1,X[valid]),a['additive_predict'](fit2,X[valid]))
    assert a['separation_table'].events_separation_demo.iloc[0]==0
    assert np.max(abs(a['probability_table'].inverse_link_of_mean_logit-a['probability_table'].mean_inverse_link))>1e-3
    checks={"activities":3,"executed_notebooks_match":True,"fresh_outputs_match":True,
        "polynomial_basis_covariance_and_F_t2":True,"independent_logistic_optimizer":True,
        "all_polynomial_step_cv_predictions":True,"independent_curvature_quadrature":True,
        "scipy_smoothing_and_all_deleted_fits":True,"affine_limits_and_trace_df":True,
        "independent_natural_spline_constraint_basis":True,"local_weighted_moments":True,
        "augmented_gaussian_gam_cv":True,"centered_terms_and_backfitting":True,
        "training_knots_and_omitted_labels":True,"separation_and_probability_averages":True}
    (ROOT/"instructor/nonlinearity-checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print("PASS: three fresh scripts and executed notebooks reproduce all public evidence.")
    print("PASS: polynomial spaces/covariance/F tests, independent logistic optimization, and every polynomial/bin CV prediction.")
    print("PASS: exact curvature quadrature, SciPy smoothing/LOO, trace limits, independent natural constraints, and local WLS.")
    print("PASS: augmented GAM CV, centered components/backfitting, training-only transformations, logistic fitting, and sparse-cell diagnosis.")

if __name__=="__main__":main()
