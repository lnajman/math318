"""Check early source coverage, retained exhibits, notebooks, and core calculations."""
from pathlib import Path
import hashlib,json,re
import nbformat
import numpy as np
from scipy.special import expit,logit,softmax
from scipy.stats import multivariate_normal
from build_materials import source_cells
from build_teaching_map import resolve_blocks
ROOT=Path(__file__).resolve().parents[1]
def load(path):return json.loads((ROOT/path).read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 chapters=load('content/early-chapters.json');manifest=load('slides/coverage.json')
 inventory=load('instructor/early-source-inventory.json')
 for row in inventory:
  assert sha(Path(row['source']))==row['sha256'] and row['fall_identical']
 early=[d for d in manifest if d['chapter']<=4]
 assert [d['source_pdf_physical_pages'] for d in early]==[41,37,64,101]
 assert sum(d['slide_count'] for d in early)==157
 for c,d in zip(chapters,early):
  assert set(p for s in d['slides'] for p in s['source_pdf_pages'])==set(range(1,c['pages']+1))
  assert {t for s in d['slides'] for t in s['topics']}=={f'{c["prefix"]}{i:02}' for i in range(1,len(c['topics'])+1)}
  assert all(s['teaching_block'] for s in d['slides'])
  assert len(c['practice'])>=5
 sources=[r for r in load('assets/slides/source/manifest.json') if r['chapter']<=7]
 displayed={f['source_figure'] for d in manifest if d['chapter']<=7 for s in d['slides'] for f in s['figures'] if f['kind']=='retained_source'}
 assert len(sources)==74 and displayed=={r['id'] for r in sources}
 for row in sources:assert sha(ROOT/row['svg'])==row['svg_sha256']
 blocks=[b for b in resolve_blocks(manifest) if b['chapter']<=7];assert len(blocks)==45
 public=load('data/teaching-map.json');assert all('instructor_cue' not in b and 'misconception' not in b for b in public)
 notebooks=[]
 for stem in ['basics','learning','regression','classification']:
  source=ROOT/f'code/foundations_{stem}.py';slug=f'foundations-{stem}'
  book=nbformat.read(ROOT/f'notebooks/{slug}.ipynb',as_version=4)
  assert [(c.cell_type,c.source) for c in book.cells]==[(c.cell_type,c.source) for c in source_cells(source)]
  code=[c for c in book.cells if c.cell_type=='code']
  assert all(c.execution_count is not None for c in code)
  assert not any(o.output_type=='error' for c in code for o in c.outputs)
  notebooks.append(slug)
 # Independent arithmetic for the preserved source examples.
 assert np.isclose((111+47)/250,.632) and np.isclose((105+99)/250,.816)
 A=np.column_stack([np.ones(3),[1.,2.,3.]]);y=np.array([1.,2.,2.5])
 b=np.linalg.lstsq(A,y,rcond=None)[0]
 assert np.allclose(b,[1/3,3/4]) and np.isclose(np.sum((y-A@b)**2),1/24)
 confusion=np.array([[9644,252],[23,81]])
 assert confusion.sum()==10000 and np.isclose((23+252)/10000,.0275)
 a=np.array([.5*.368*.484*.226,.5*.030*.130*.616]);posterior=a/a.sum()
 assert np.allclose(posterior,[.944,.056],atol=.0005)
 # Check common-covariance Gaussian Bayes against linear discriminant scores.
 grid=np.array([[-1,.5],[0,0],[1,2]])
 means=np.array([[-1,0],[1,1],[0,-1]]);cov=np.array([[1,.3],[.3,2.]])
 prior=np.array([.2,.5,.3]);inverse=np.linalg.inv(cov)
 density=np.column_stack([multivariate_normal.pdf(grid,m,cov) for m in means])*prior
 scores=grid@inverse@means.T-.5*np.einsum('ij,jk,ik->i',means,inverse,means)+np.log(prior)
 assert np.allclose(density/density.sum(1,keepdims=True),softmax(scores,axis=1))
 p=expit(-2+.8*np.linspace(-2,2,20));s0,s1=.1,.7
 ps=s1*p/(s1*p+s0*(1-p));pi=p.mean();pis=s1*pi/(s1*pi+s0*(1-pi))
 assert np.allclose(expit(logit(ps)+logit(pi)-logit(pis)),p)
 # Verify reported synthetic summaries from saved numeric evidence independently.
 import pandas as pd
 bias=pd.read_csv(ROOT/'data/foundations/foundations-learning/bias-variance.csv')
 assert np.allclose(bias.risk,bias.bias_squared+bias.variance+bias.noise)
 coeff=pd.read_csv(ROOT/'data/foundations/foundations-regression/coefficients.csv')
 obs=pd.read_csv(ROOT/'data/foundations/foundations-regression/observations.csv')
 B=np.column_stack([np.ones(len(obs)),obs.x,obs.z,obs.group==1,obs.group==2,obs.x*obs.z])
 assert np.allclose(np.linalg.lstsq(B,obs.y,rcond=None)[0],coeff.estimate)
 report=dict(early_slides=157,early_source_pages=243,early_topic_groups=40,retained_early_exhibits=58,
             retained_exhibits_all_chapters=74,teaching_blocks=45,notebooks_checked=notebooks,
             original_source_hashes_unchanged=True,source_example_arithmetic=True,
             gaussian_bayes_equals_lda_scores=True,case_control_correction=True,
             synthetic_bias_variance_identity=True,synthetic_ols_independent_fit=True)
 (ROOT/'instructor/early-content-checks.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
