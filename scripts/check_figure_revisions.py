"""Check preservation, provenance, and the new numerical figure annotations."""
from __future__ import annotations
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_triangular
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
def load(p):return json.loads((ROOT/p).read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    baseline=load('scripts/slide-content-baseline.json')
    manifest=load('slides/coverage.json');by_ch={d['chapter']:d for d in manifest}
    report={'preserved_sections':0,'preserved_equations':0,'checks':{}}
    math={"np":np,"CubicSpline":CubicSpline}
    for node in ast.parse((ROOT/'code/splines_local.py').read_text()).body:
        if isinstance(node,ast.FunctionDef) and node.name in ['natural_basis','truncated_basis','regression_spline_fit']:
            exec(compile(ast.Module(body=[node],type_ignores=[]),'code/splines_local.py','exec'),math)
    for ch,old in baseline.items():
        sections={re.search(r'#([\w-]+)',part.splitlines()[0]).group(1):part
                  for part in re.split(r'(?m)(?=^## )',(ROOT/f'slides/chapter{ch}.qmd').read_text())[1:]}
        for item in old:
            assert item['id'] in sections,(ch,'lost section',item['id'])
            part=sections[item['id']];head=part.splitlines()[0]
            body=part.split('<!-- slide-sources -->')[0].split('\n',1)[1]
            body=re.sub(r'!\[[^\]]*\]\([^\n]+\)','',body).strip()
            assert hashlib.sha256(body.encode()).hexdigest()==item['body_sha256'],(ch,item['id'],'original body changed')
            assert re.search(r'data-source="([^"]+)"',head).group(1)==item['source']
            assert re.search(r'data-topic="([^"]+)"',head).group(1)==item['topics']
            report['preserved_sections']+=1;report['preserved_equations']+=len(item['math'])
    actions=load('scripts/figure-implementation.json')
    assert len(actions)==52 and len({r['assessment_id'] for r in actions})==52
    for row in actions:
        anchors={s['id'] for s in by_ch[row['chapter']]['slides']}
        assert row['status']=='implemented' and set(row['anchors'])<=anchors,row['assessment_id']
    excerpts=[r for r in load('assets/slides/source/manifest.json') if 5<=r['chapter']<=7]
    displayed={f['source_figure'] for d in manifest if 5<=d['chapter']<=7 for s in d['slides'] for f in s['figures'] if f['kind']=='retained_source'}
    assert displayed=={r['id'] for r in excerpts} and len(excerpts)==16
    for item in excerpts:
        assert digest(ROOT/item['svg'])==item['svg_sha256'],item['id']
    config=ROOT/'instructor/figure-source-paths.json'
    if config.exists():
        originals=json.loads(config.read_text())
        for item in excerpts:assert digest(Path(originals[str(item['chapter'])]))==item['source_sha256']
        report['checks']['source_pdfs_unchanged']=True
    # Independent calculations from the figure evidence, not copied labels.
    portfolio=pd.read_csv(ROOT/'data/slide-figure-revisions/portfolio-samples.csv')
    for sample,tab in portfolio.groupby('sample'):
        assert len(tab)==100
        vx,vy=tab.X.var(),tab.Y.var();c=tab.X.cov(tab.Y)
        assert np.allclose((vy-c)/(vx+vy-2*c),tab.alpha_hat)
    cities=pd.read_csv(ROOT/'data/slide-figure-revisions/cities.csv')
    raw=cities[['population','advertising']].to_numpy();Z=(raw-raw.mean(0))/raw.std(0)
    assert np.allclose(Z,cities[['standardized_population','standardized_advertising']])
    summary=load('data/slide-figure-revisions/summary.json')
    covariance=np.cov(Z,rowvar=False,ddof=0);eig,U=np.linalg.eigh(covariance)
    phi=np.array(summary['pca_standardized_loading']);scores=cities[['PC1','PC2']].to_numpy()
    assert np.allclose(covariance@phi,eig[-1]*phi)
    assert np.allclose(Z@phi,scores[:,0]) and abs(np.cov(scores,rowvar=False)[0,1])<1e-12
    raw_phi=np.array(summary['pca_raw_loading']);raw_cov=np.cov(raw,rowvar=False,ddof=0)
    assert np.linalg.norm(raw_cov@raw_phi-(raw_phi@raw_cov@raw_phi)*raw_phi)<1e-10
    assert abs(raw_phi@phi)<.999
    assert np.isclose(summary['bootstrap_observed_reference'],load('data/resampling/bootstrap-methods/summary.json')['alpha_hat'])
    assert summary['bootstrap_true_reference']==.6
    cv=pd.read_csv(ROOT/'data/model-selection/regularization-methods/penalty-cv.csv')
    coefs=pd.read_csv(ROOT/'data/model-selection/regularization-methods/coefficient-paths.csv')
    obs=pd.read_csv(ROOT/'data/model-selection/regularization-methods/observations.csv');dev=obs[obs.split=='development']
    X=dev[[f'x{j}' for j in range(1,8)]].to_numpy();X=(X-X.mean(0))/X.std(0)
    ols=np.linalg.lstsq(X,dev.y-dev.y.mean(),rcond=None)[0]
    for method,order in [('Ridge',2),('Lasso',1)]:
        scores=cv[cv.method==method];chosen=scores.loc[scores.cv_mse.idxmin()]
        assert np.isclose(chosen.lambda_math,summary[method.lower()+'_chosen_lambda'])
        path=coefs[coefs.method==method];row=path.iloc[np.argmin(abs(path.lambda_math-chosen.lambda_math))]
        ratio=np.linalg.norm(row[[f'x{j}' for j in range(1,8)]].to_numpy(dtype=float),ord=order)/np.linalg.norm(ols,ord=order)
        assert np.isclose(ratio,summary[method.lower()+'_chosen_relative_norm'])
    subset=pd.read_csv(ROOT/'data/model-selection/subset-selection/subset-cv.csv');tab=subset[subset.method=='forward']
    best=tab.loc[tab.cv_mse.idxmin()];threshold=float(best.cv_mse+best.heuristic_se)
    simpler=int(tab[tab.cv_mse<=threshold].k.min())
    assert int(best.k)==6 and simpler==4 and np.isclose(threshold,summary['forward_one_se']['threshold'])
    # QR propagation independently checks the new SVD/pseudoinverse intervals.
    obs=pd.read_csv(ROOT/'data/nonlinearity/splines-local/observations.csv');dev=obs[obs.split=='development'].sort_values('x')
    x,y=dev.x.to_numpy(),dev.response.to_numpy();bands=pd.read_csv(ROOT/'data/slide-figure-revisions/spline-bands.csv')
    max_error=0
    for method,tab in bands.groupby('method'):
        state,beta=math['regression_spline_fit'](method,3,x,y)
        A=math['natural_basis'](x,state) if method=='natural' else math['truncated_basis'](x,state[1:-1],3)
        B=math['natural_basis'](tab.x.to_numpy(),state) if method=='natural' else math['truncated_basis'](tab.x.to_numpy(),state[1:-1],3)
        Q,R=np.linalg.qr(A);d=A.shape[1];hat=solve_triangular(R.T,B.T,lower=True).T
        scale=np.linalg.norm(y-Q@(Q.T@y))**2/(len(y)-d)
        half=t.ppf(.975,len(y)-d)*np.sqrt(scale*np.sum(hat*hat,axis=1))
        predicted=B@solve_triangular(R,Q.T@y)
        error=max(np.max(abs(predicted-tab['mean'])),np.max(abs(predicted-half-tab.lower)),np.max(abs(predicted+half-tab.upper)))
        max_error=max(max_error,float(error));assert error<1e-7
    assert summary['ordinary_natural_dimensions']=={'ordinary':7,'natural':5,'interior_knots':3}
    assert summary['equal_dimension_parameters']=={'polynomial':15,'natural':15}
    # The illustrative outcome-only sampling rates give the displayed log-odds shift.
    x=np.linspace(-2,2,25);p=1/(1+np.exp(-(-1+.65*x)));sample=.6*p/(.6*p+.2*(1-p))
    shift=np.log(sample/(1-sample))-np.log(p/(1-p))
    assert np.allclose(shift,summary['case_control_log_odds_shift'])
    report.update({'implemented_assessment_units':52,'retained_source_exhibits':16,
                   'slides_by_chapter':{str(d['chapter']):d['slide_count'] for d in manifest},
                   'displayed_figures':sum(len(s['figures']) for d in manifest for s in d['slides']),
                   'interval_qr_max_difference':max_error})
    report['checks'].update({'paired_samples':True,'pca_metrics_and_scores':True,'bootstrap_references':True,
                            'linked_cv_paths':True,'one_se_rule':True,'spline_intervals_and_dimensions':True,
                            'case_control_shift':True,'source_asset_hashes':True})
    (ROOT/'instructor/figure-revision-checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
