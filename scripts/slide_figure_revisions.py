"""Figures added/refined after the source-by-source pedagogical assessment.

Called by build_slide_figures.py after its base plots, sharing the checked
mathematical functions. Original empirical exhibits are extracted separately.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy.stats import t as student_t

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/slides'
DATA=ROOT/'data/slide-figure-revisions'
INK,TEAL,OCHRE,MUTED='#17343c','#00695c','#a65c1b','#738b91'

def read(folder,name):return pd.read_csv(ROOT/'data'/folder/(name+'.csv'))
def save(fig,name,top=1):
    fig.tight_layout(pad=.75,rect=(0,0,1,top))
    fig.savefig(OUT/(name+'.svg'),metadata={'Date':None})
    plt.close(fig)
def diagram():
    fig,ax=plt.subplots(figsize=(10.5,4.4));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');return fig,ax
def box(ax,x,y,w,h,text,color='#e7f0eb',size=17):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor=MUTED,linewidth=1.3))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color=INK,linespacing=1.45)
def arrow(ax,a,b,color=TEAL):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=17,linewidth=1.8,color=color))

def build_revisions(math):
    DATA.mkdir(parents=True,exist_ok=True)
    checks={}
    # Generic training/test error sketch: training remains below test.
    x=np.linspace(0,1,300);training=.75*np.exp(-3*x)+.12;test=training+.08+1.2*x*x
    fig,ax=plt.subplots(figsize=(10.5,4.8))
    ax.plot(x,training,':',color=MUTED,lw=3,label='Training loss')
    ax.plot(x,test,color=TEAL,lw=3,label='Test loss')
    best=int(test.argmin());ax.scatter(x[best],test[best],color=OCHRE,s=80,zorder=4)
    ax.annotate('Illustrative minimum',(x[best],test[best]),(.4,.94),textcoords='axes fraction',arrowprops={'arrowstyle':'-','color':OCHRE},fontsize=17)
    ax.text(.02,.72,'Underfitting',transform=ax.transAxes);ax.text(.78,.72,'Overfitting',transform=ax.transAxes)
    ax.set(xlabel='Model flexibility',ylabel='Prediction loss',xticks=[],yticks=[]);ax.legend(frameon=False,loc='lower left')
    save(fig,'training-test-tradeoff');checks['schematic_training_below_test']=bool(np.all(training<test))

    # Explicit random allocation of row IDs.
    fig,ax=diagram();chosen=set(np.random.default_rng(318508).choice(np.arange(1,25),12,replace=False))
    ax.text(.02,.93,'Observed rows with a random split',fontsize=20)
    for j in range(24):
        col='#c2dacc' if j+1 in chosen else '#ead9c5'
        box(ax,.025+j*.039,.69,.035,.12,str(j+1),col,size=11)
    for y,ids,label,col in [(.39,sorted(chosen),'Training rows','#c2dacc'),(.12,[j for j in range(1,25) if j not in chosen],'Validation rows','#ead9c5')]:
        ax.text(.02,y+.13,label,fontsize=18)
        for j,row in enumerate(ids):box(ax,.24+j*.06,y,.053,.12,str(row),col,size=14)
    save(fig,'validation-partition')
    # The wrong and right feature-selection boundaries.
    fig,ax=diagram();ax.text(.02,.93,'Selection using all outcomes',fontsize=20,color=OCHRE)
    box(ax,.025,.64,.28,.19,'Select features\nusing all labels','#f4e8dc')
    box(ax,.37,.64,.25,.19,'Cross-validate\nclassifier only','#f4e8dc')
    box(ax,.70,.64,.275,.19,'Held-out labels\nalready influenced X','#f4e8dc',16)
    arrow(ax,(.31,.735),(.365,.735),OCHRE);arrow(ax,(.625,.735),(.695,.735),OCHRE)
    ax.text(.02,.47,'Selection within every training fold',fontsize=20,color=TEAL)
    ax.add_patch(Rectangle((.015,.125),.64,.255,facecolor='#f3f7f3',edgecolor=TEAL,linestyle='--',lw=1.5))
    box(ax,.03,.15,.27,.19,'Select and tune\non training rows')
    box(ax,.365,.15,.27,.19,'Fit transformations\nand classifier')
    box(ax,.71,.15,.265,.19,'Score the\nomitted fold','#ead9c5')
    arrow(ax,(.305,.245),(.36,.245));arrow(ax,(.64,.245),(.705,.245))
    ax.text(.02,.015,'Repeat the entire training procedure for every omitted fold',fontsize=17)
    save(fig,'selection-boundaries')

    # Same population covariance, fresh paired samples and computed estimates.
    rng=np.random.default_rng(318538);cov=np.array([[1,.5],[.5,1.25]])
    fig,axes=plt.subplots(2,2,figsize=(10.5,5.5));rows=[];estimates=[]
    for j,ax in enumerate(axes.flat,1):
        xy=rng.multivariate_normal([0,0],cov,size=100);s=np.cov(xy,rowvar=False)
        alpha=(s[1,1]-s[0,1])/(s[0,0]+s[1,1]-2*s[0,1]);estimates.append(float(alpha))
        ax.scatter(*xy.T,s=12,color=TEAL,alpha=.65)
        ax.set(title=rf'Sample {j}: $\hat\alpha={alpha:.3f}$',xlabel='Return X',ylabel='Return Y',xlim=(-3.5,3.5),ylim=(-3.5,3.5))
        rows.extend({'sample':j,'X':a,'Y':b,'alpha_hat':alpha} for a,b in xy)
    pd.DataFrame(rows).to_csv(DATA/'portfolio-samples.csv',index=False);save(fig,'allocation-samples')
    checks['allocation_sample_estimates']=estimates
    fig,ax=diagram();original=[['1','4.3','2.4'],['2','2.1','1.1'],['3','5.3','2.8']]
    colors={1:'#e4e9e7',2:'#ead9c5',3:'#c2dacc'}
    ax.text(.04,.94,'Original paired rows',fontsize=21);ax.text(.62,.94,'One bootstrap sample',fontsize=21)
    for x0,table in [(.04,original),(.62,[original[2],original[0],original[2]])]:
        for j,label in enumerate(['Row','X','Y']):ax.text(x0+j*.105+.045,.82,label,ha='center',fontsize=18)
        for i,row in enumerate(table):
            for j,value in enumerate(row):box(ax,x0+j*.105,.62-i*.16,.095,.13,value,colors[int(row[0])],18)
    arrow(ax,(.38,.55),(.58,.55));ax.text(.48,.72,'Indices\n(3, 1, 3)',ha='center',fontsize=18)
    ax.text(.04,.07,'Copy whole (X, Y) rows; row 3 repeats and row 2 is omitted',fontsize=18)
    save(fig,'bootstrap-paired-rows')
    fig,ax=diagram()
    for y,title,left,middle,right in [(.60,'Repeated sampling',r'Population $P$',r'New sample $D_n$',r'Estimate $\hat\theta$'),(.19,'Conditional bootstrap',r'Empirical $P_n$',r'Resample $D_n^*$',r'Estimate $\hat\theta^*$')]:
        ax.text(.025,y+.245,title,fontsize=20)
        for xx,text in [(.025,left),(.37,middle),(.715,right)]:box(ax,xx,y,.26,.17,text,size=19)
        arrow(ax,(.29,y+.085),(.365,y+.085));arrow(ax,(.635,y+.085),(.71,y+.085))
    ax.text(.025,.035,r'Hold the observed $D_n$ fixed and repeat bootstrap resampling B times',fontsize=17)
    save(fig,'bootstrap-worlds')
    fig,ax=diagram();ax.text(.02,.94,'Construct every score without its own outcome',fontsize=21)
    box(ax,.02,.62,.28,.19,'Select, tune, and fit\non training folds')
    box(ax,.02,.20,.28,.20,'Predict each\nomitted fold','#ead9c5')
    arrow(ax,(.16,.615),(.16,.405));ax.text(.35,.52,'Repeat over all folds',fontsize=15)
    box(ax,.38,.20,.25,.20,r'$\tilde y_1,\ldots,\tilde y_n$'+'\nOne score per row',size=18)
    box(ax,.72,.20,.26,.20,'Second-stage model\nOutcome ~ score + X',size=16)
    box(ax,.72,.62,.26,.19,'Fixed clinical\npredictors X',size=18)
    arrow(ax,(.305,.30),(.375,.30));arrow(ax,(.635,.30),(.715,.30));arrow(ax,(.85,.615),(.85,.405))
    ax.text(.02,.04,'Second-stage inference still needs a justified null reference',fontsize=18)
    save(fig,'prevalidation-flow')

    # Common reference vs conditional centering in bootstrap panels.
    summ=json.loads((ROOT/'data/resampling/bootstrap-methods/summary.json').read_text())
    sampling=read('resampling/bootstrap-methods','sampling-alpha').alpha
    bootstrap=read('resampling/bootstrap-methods','bootstrap-alpha').alpha
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8),sharex=True,sharey=True)
    for ax,values,title,color in zip(axes,[sampling,bootstrap],['New population samples','Bootstrap from one sample'],[MUTED,TEAL]):
        ax.hist(values,bins=26,color=color,alpha=.8,density=True)
        ax.axvline(.6,color=OCHRE,lw=2,label='True value 0.600')
        ax.set(xlabel='Allocation estimate',title=title)
    observed=axes[1].axvline(summ['alpha_hat'],color=INK,lw=2,ls='--')
    fig.legend([axes[0].lines[0],observed],['True value 0.600',f"Observed estimate {summ['alpha_hat']:.3f}"],frameon=False,fontsize=13,ncol=2,loc='upper center')
    axes[0].set_ylabel('Density');save(fig,'allocation-distributions',top=.88)
    checks['bootstrap_true_reference']=.6;checks['bootstrap_observed_reference']=summ['alpha_hat']
    d=read('resampling/bootstrap-methods','bootstrap-coefficients');fig,ax=plt.subplots(figsize=(10.5,4.8))
    ax.hist(d.slope,bins=35,color=TEAL,alpha=.8);ax.axvline(d.slope.mean(),color=OCHRE,lw=2,label='Bootstrap mean')
    ax.set(xlabel='Pairs-bootstrap slope',ylabel='Replicates');ax.legend(frameon=False);save(fig,'bootstrap-slope')

    # Magnify small criterion differences without changing data.
    d=read('model-selection/subset-selection','criteria')
    for name,series,ylabel in [('criteria',[('cp','Cp',TEAL),('bic_error_scale','BIC, error scale',OCHRE)],'Penalized score'),('adjusted-r2',[('r2','Training R²',MUTED),('adjusted_r2','Adjusted R²',TEAL)],'R² measure')]:
        fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
        for ax,tab,title in [(axes[0],d,'Full range'),(axes[1],d[d.k>=3],'Detail after k = 3')]:
            for col,label,color in series:ax.plot(tab.k,tab[col],'o-',color=color,label=label,lw=2)
            ax.set(xlabel='Predictor columns k',ylabel=ylabel,title=title,xticks=tab.k)
            ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        axes[0].legend(frameon=False,fontsize=13);save(fig,name)

    # A computed one-SE example complements the source's unadorned minima.
    d=read('model-selection/subset-selection','subset-cv')
    rules=read('model-selection/subset-selection','one-se-rule')
    rule=rules[rules.method=='forward'].iloc[0]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
    for method,color in [('best',TEAL),('forward',OCHRE),('backward','#78668d')]:
        tab=d[d.method==method];axes[0].plot(tab.k,tab.cv_mse,'o-',label=method,color=color,lw=2)
    tab=d[d.method=='best'];axes[0].plot(tab.k,tab.training_mse,':',color=MUTED,label='Best training')
    axes[0].set(xlabel='Predictor columns k',ylabel='MSE',title='Compare complete searches',xticks=range(8));axes[0].legend(frameon=False,fontsize=11)
    tab=d[(d.method=='forward')&(d.k>=4)]
    axes[1].errorbar(tab.k,tab.cv_mse,yerr=tab.heuristic_se,fmt='o-',color=OCHRE,capsize=4,label='Forward CV ±1 SE')
    axes[1].axhline(rule.threshold,color=TEAL,ls='--',label='One-SE threshold')
    axes[1].axvline(rule.one_se_k,color=TEAL,ls=':',label=f'One-SE k = {int(rule.one_se_k)}')
    axes[1].scatter([rule.minimum_k],[float(d[(d.method=='forward')&(d.k==rule.minimum_k)].cv_mse.iloc[0])],marker='*',s=150,color=INK,label=f'Minimum k = {int(rule.minimum_k)}',zorder=5)
    axes[1].set(xlabel='Predictor columns k',ylabel='MSE (detail)',title='Parsimony within an allowance',xticks=range(4,8));axes[1].legend(frameon=False,fontsize=10)
    axes[1].set_ylim(float((tab.cv_mse-tab.heuristic_se).min())-.02,float((tab.cv_mse+tab.heuristic_se).max())+.10)
    save(fig,'subset-cv');checks['forward_one_se']={k:float(rule[k]) for k in ['minimum_k','one_se_k','threshold']}

    coefs=read('model-selection/regularization-methods','coefficient-paths');cv=read('model-selection/regularization-methods','penalty-cv')
    obs=read('model-selection/regularization-methods','observations');dev=obs[obs.split=='development']
    Z=dev[[f'x{j}' for j in range(1,8)]].to_numpy();Z=(Z-Z.mean(0))/Z.std(0)
    ols=np.linalg.lstsq(Z,dev.y-dev.y.mean(),rcond=None)[0]
    for method,order in [('Ridge',2),('Lasso',1)]:
        tab=cv[cv.method==method].reset_index(drop=True);chosen=tab.loc[tab.cv_mse.idxmin()]
        path=coefs[coefs.method==method].reset_index(drop=True);B=path[[f'x{j}' for j in range(1,8)]].to_numpy()
        ratio=np.linalg.norm(B,ord=order,axis=1)/np.linalg.norm(ols,ord=order)
        ix=int(np.argmin(abs(path.lambda_math-chosen.lambda_math)));chosen_ratio=float(ratio[ix])
        assert abs(path.lambda_math.iloc[ix]-chosen.lambda_math)<1e-10
        for abscissa,suffix,label,mark in [(path.lambda_math,'lambda','λ in RSS + λ penalty',chosen.lambda_math),(ratio,'norm',f'Relative L{order} norm',chosen_ratio)]:
            fig,ax=plt.subplots(figsize=(10.5,4.8))
            for j in range(7):ax.plot(abscissa,B[:,j],label=f'x{j+1}',lw=2)
            if suffix=='lambda':ax.set_xscale('log')
            ax.axvline(mark,color=INK,ls='--',lw=1.5)
            ax.set(xlabel=label,ylabel='Standardized slope');ax.legend(frameon=False,ncol=4,fontsize=14)
            save(fig,method.lower()+'-'+suffix)
        fig,axes=plt.subplots(1,2,figsize=(10.5,4.8));near=tab[(tab.lambda_math>=chosen.lambda_math/8)&(tab.lambda_math<=chosen.lambda_math*8)]
        for ax,data,title in [(axes[0],tab,'Full penalty range'),(axes[1],near,'Detail near the minimum')]:
            ax.plot(data.lambda_math,data.cv_mse,color=TEAL,lw=2.5)
            ax.axvline(chosen.lambda_math,color=OCHRE,ls='--',label='Minimum CV')
            ax.set(xscale='log',xlabel='λ in RSS + λ penalty',ylabel='CV MSE',title=title)
        axes[0].legend(frameon=False,fontsize=13);save(fig,method.lower()+'-cv')
        checks[method.lower()+'_chosen_lambda']=float(chosen.lambda_math)
        checks[method.lower()+'_chosen_relative_norm']=chosen_ratio
        if method=='Lasso':
            fig,axes=plt.subplots(1,2,figsize=(10.5,4.8));cv_ratio=tab.l1_norm/np.linalg.norm(ols,ord=1)
            assert np.allclose(cv_ratio,ratio)
            axes[0].plot(cv_ratio,tab.cv_mse,color=TEAL,lw=2.5)
            axes[0].set(xlabel='Relative L1 norm',ylabel='CV MSE',title='Choose the penalty')
            for j in range(7):axes[1].plot(ratio,B[:,j],label=f'x{j+1}',lw=2)
            axes[1].set(xlabel='Relative L1 norm',ylabel='Standardized slope',title='Read the selected coefficients')
            for ax in axes:ax.axvline(chosen_ratio,color=OCHRE,ls='--',lw=2)
            axes[1].legend(frameon=False,ncol=3,fontsize=11);save(fig,'lasso-tuning-linked')

    # PCA on exactly the same cities in two different metrics.
    rng=np.random.default_rng(31866);pop=rng.normal(40,10,100);ad=.5*pop+rng.normal(0,2,100)
    raw=np.column_stack([pop,ad]);centered=raw-raw.mean(0);Z=centered/raw.std(0)
    _,_,Vraw=np.linalg.svd(centered,full_matrices=False);_,_,V=np.linalg.svd(Z,full_matrices=False)
    for vectors in [Vraw,V]:
        if vectors[0].sum()<0:vectors[0]*=-1
    scores=Z@V.T;pd.DataFrame({'population':pop,'advertising':ad,'standardized_population':Z[:,0],'standardized_advertising':Z[:,1],'PC1':scores[:,0],'PC2':scores[:,1]}).to_csv(DATA/'cities.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
    for ax,A,vectors,title,scale in [(axes[0],centered,Vraw,'Centered original units',25),(axes[1],Z,V,'Standardized coordinates',3)]:
        ax.scatter(*A.T,s=16,color=TEAL,alpha=.65)
        for j,color in [(0,OCHRE),(1,INK)]:ax.plot([-scale*vectors[j,0],scale*vectors[j,0]],[-scale*vectors[j,1],scale*vectors[j,1]],color=color,label=f'PC{j+1}')
        ax.set(xlabel='Population',ylabel='Advertising',title=title,aspect='equal');ax.legend(frameon=False,fontsize=12)
    save(fig,'pca-geometry')
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8));axes[0].scatter(*Z.T,s=18,color=TEAL,alpha=.6)
    for j in range(20):
        projection=scores[j,0]*V[0];axes[0].plot([Z[j,0],projection[0]],[Z[j,1],projection[1]],color=MUTED,lw=.9)
    for j,color in [(0,OCHRE),(1,INK)]:axes[0].plot([-3*V[j,0],3*V[j,0]],[-3*V[j,1],3*V[j,1]],color=color,label=f'PC{j+1}')
    axes[0].set(xlabel='Standardized population',ylabel='Standardized advertising',aspect='equal');axes[0].legend(frameon=False,fontsize=12)
    axes[1].scatter(*scores.T,s=18,color=TEAL,alpha=.6);axes[1].set(xlabel='PC1 score',ylabel='PC2 score',aspect='equal',ylim=(-3,3));save(fig,'pca-rotation')
    checks['pca_raw_loading']=Vraw[0].tolist();checks['pca_standardized_loading']=V[0].tolist()
    checks['pca_score_covariance']=np.cov(scores,rowvar=False,ddof=0).tolist()
    assert abs(np.cov(scores,rowvar=False)[0,1])<1e-12

    # A true jump is drawn as separate pieces, with one-sided endpoints.
    grid=np.linspace(0,1,400)
    def base(v):return .4+.2*v-.7*v*v+.6*v**3
    fig,axes=plt.subplots(2,2,figsize=(10.5,5.8))
    titles=['Discontinuous pieces','C0 join with a slope change','C2 cubic spline','Continuous linear spline']
    values=[base(grid)+.3*(grid>=.5),base(grid)+.8*np.maximum(grid-.5,0),base(grid)+8*np.maximum(grid-.5,0)**3,.4+.5*grid+.7*np.maximum(grid-.5,0)]
    for j,(ax,f,title) in enumerate(zip(axes.flat,values,titles)):
        if j==0:
            left=grid<.5;right=~left;ax.plot(grid[left],f[left],color=TEAL,lw=2.5);ax.plot(grid[right],f[right],color=TEAL,lw=2.5)
            ax.scatter([.5],[base(.5)],facecolor='white',edgecolor=TEAL,s=50,zorder=5)
            ax.scatter([.5],[base(.5)+.3],color=TEAL,s=50,zorder=5)
        else:ax.plot(grid,f,color=TEAL,lw=2.5)
        ax.axvline(.5,color=MUTED,ls=':',lw=1);ax.set(title=title,xlabel='x',ylabel='f(x)')
    save(fig,'continuity');checks['discontinuous_jump']=.3
    # Single-hinge builds before the full basis panels.
    for degree in [1,3]:
        base_values=.3+.5*grid if degree==1 else .8+.2*grid+.3*grid**2-.1*grid**3
        extra=(.8 if degree==1 else 5)*np.maximum(grid-.6,0)**degree
        fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
        axes[0].plot(grid,base_values,'--',color=OCHRE,label='Base function',lw=2)
        axes[0].plot(grid,base_values+extra,color=TEAL,label='Base + added term',lw=2.5)
        axes[1].plot(grid,extra,color=TEAL,lw=2.5,label=r'$a(x-0.6)_+$' if degree==1 else r'$a(x-0.6)^3_+$')
        for ax in axes:ax.axvline(.6,color=MUTED,ls=':');ax.set(xlabel='x');ax.legend(frameon=False,fontsize=13)
        axes[0].set_ylabel('f(x)');axes[1].set_ylabel('Added term');save(fig,f'hinge-build-{degree}')
    for degree,beta in [(1,[.5,.4,.9,-1.6]),(3,[.9,.2,.3,-.1,-2.,3.])]:
        B=math['truncated_basis'](grid,[.35,.65],degree);fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
        axes[0].plot(grid,B@beta,color=TEAL,lw=2.5);axes[0].set(xlabel='x',ylabel='f(x)')
        names=[r'$x$']+([r'$x^2$',r'$x^3$'] if degree==3 else [])
        names += [rf'$(x-{k})_+$' if degree==1 else rf'$(x-{k})^3_+$' for k in ['0.35','0.65']]
        for j,label in enumerate(names,1):axes[1].plot(grid,B[:,j],label=label,lw=2)
        for ax in axes:
            for knot in [.35,.65]:ax.axvline(knot,color=MUTED,ls=':',lw=1)
        axes[1].set(xlabel='x',ylabel='Nonconstant basis');axes[1].legend(frameon=False,ncol=1,fontsize=11)
        save(fig,f'basis-{degree}')

    obs=read('nonlinearity/splines-local','observations');dev=obs[obs.split=='development'].sort_values('x')
    x,y=dev.x.to_numpy(),dev.response.to_numpy();g=np.linspace(x.min()-.04,x.max()+.04,300)
    fig,ax=plt.subplots(figsize=(10.5,4.8));ax.scatter(x,y,s=16,color=MUTED,alpha=.5);band_rows=[]
    for method,color,count in [('cubic',OCHRE,7),('natural',TEAL,5)]:
        state,beta=math['regression_spline_fit'](method,3,x,y)
        A=math['natural_basis'](x,state) if method=='natural' else math['truncated_basis'](x,state[1:-1],3)
        B=math['natural_basis'](g,state) if method=='natural' else math['truncated_basis'](g,state[1:-1],3)
        rank=np.linalg.matrix_rank(A);assert rank==count
        fitted=B@beta;sigma2=np.sum((y-A@beta)**2)/(len(y)-rank)
        se=np.sqrt(sigma2*np.sum((B@np.linalg.pinv(A))**2,axis=1));half=student_t.ppf(.975,len(y)-rank)*se
        ax.fill_between(g,fitted-half,fitted+half,color=color,alpha=.12)
        ax.plot(g,fitted,color=color,lw=2.5,label=f'{method.capitalize()}: {rank} parameters')
        band_rows.extend({'method':method,'x':xx,'mean':ff,'lower':ff-hh,'upper':ff+hh,'parameters':rank} for xx,ff,hh in zip(g,fitted,half))
    for knot in state[1:-1]:ax.axvline(knot,color=MUTED,ls=':',lw=1)
    for boundary in [x.min(),x.max()]:ax.axvline(boundary,color=INK,ls='--',lw=1)
    ax.set(xlabel='x (dotted interior knots; dashed boundaries)',ylabel='Mean and pointwise 95% interval');ax.legend(frameon=False,fontsize=13)
    save(fig,'natural-cubic');pd.DataFrame(band_rows).to_csv(DATA/'spline-bands.csv',index=False)
    checks['ordinary_natural_dimensions']={'ordinary':7,'natural':5,'interior_knots':3}
    state,beta=math['regression_spline_fit']('natural',13,x,y);poly=np.polynomial.Polynomial.fit(x,y,14)
    for values,name,tails in [(np.linspace(x.min(),x.max(),350),'equal-df',False),(np.linspace(-.1,1.1,350),'equal-df-tails',True)]:
        fig,ax=plt.subplots(figsize=(10.5,4.8));ax.scatter(x,y,s=15,color=MUTED,alpha=.5)
        ax.plot(values,poly(values),color=OCHRE,label='Degree 14: 15 parameters',lw=2)
        ax.plot(values,math['regression_predict']('natural',state,beta,values),color=TEAL,label='Natural: 15 parameters',lw=2.5)
        if tails:
            ax.set_yscale('symlog',linthresh=2)
            for b in [x.min(),x.max()]:ax.axvline(b,color=MUTED,ls=':')
        ax.set(xlabel='x',ylabel='Response (symmetric log)' if tails else 'Response (linear scale)')
        ax.legend(frameon=False,fontsize=13);save(fig,name)
    checks['equal_dimension_parameters']={'polynomial':15,'natural':len(beta)}
    s=json.loads((ROOT/'data/nonlinearity/splines-local/summary.json').read_text());g=np.linspace(x.min(),x.max(),300)
    fig,ax=plt.subplots(figsize=(10.5,4.8));ax.scatter(x,y,s=23,color=MUTED,alpha=.6,zorder=3)
    for lam,label in [(0.,'Interpolating limit'),(s['selected_lambda'],'LOOCV choice'),(s['lambda_for_df6'],'Total df = 6'),(1e4,'Linear limit')]:
        ax.plot(g,math['smooth_predict'](x,y,lam,g),label=label,lw=2)
    ax.set(xlabel='x (observed range)',ylabel='Fitted response');ax.legend(frameon=False,ncol=2,fontsize=13);save(fig,'smoothing-fits')
    fig,ax=plt.subplots(figsize=(10.5,4.8));ax.scatter(x,y,s=18,color=MUTED,alpha=.5)
    for span,color in [(.2,OCHRE),(.5,TEAL)]:ax.plot(g,math['local_linear'](x,y,g,span),label=f'Span {span}',color=color,lw=2.5)
    ax.set(xlabel='x (observed range)',ylabel='Fixed-weight local linear fit');ax.legend(frameon=False);save(fig,'local-spans')
    for target in [.25,.7]:
        weights=math['local_weights'](x,target,.4);A=np.column_stack([np.ones(len(x)),x-target])
        beta=np.linalg.lstsq(A*np.sqrt(weights[:,None]),y*np.sqrt(weights),rcond=None)[0]
        fig,ax=plt.subplots(figsize=(10.5,4.8));sc=ax.scatter(x,y,c=weights,cmap='Greens',vmin=0,vmax=1,s=40,edgecolor=MUTED,lw=.4)
        nearby=np.linspace(x[weights>0].min(),x[weights>0].max(),100)
        ax.plot(nearby,beta[0]+beta[1]*(nearby-target),color=OCHRE,lw=3);ax.axvline(target,color=OCHRE,ls=':')
        ax.scatter(target,beta[0],marker='*',s=170,color=OCHRE,zorder=5)
        ax.set(xlabel='x',ylabel='Response');fig.colorbar(sc,ax=ax,label='Local weight');save(fig,f'local-window-{int(target*100)}')
    # Explicit simulated-category labels on the two existing effect plots.
    # Their numeric fits are unchanged; update labels in generated SVG text.
    for name in ['gam-education','logistic-gam-education']:
        p=OUT/(name+'.svg');svg=p.read_text();svg=svg.replace('>Education</text>','>Simulated education category</text>');p.write_text(svg)
    fig,ax=plt.subplots(figsize=(10.5,4.8));xx=np.linspace(-2,2,200);delta=np.log(3)
    ax.plot(xx,-1+.65*xx,color=TEAL,lw=3,label='Population')
    ax.plot(xx,-1+delta+.65*xx,'--',color=OCHRE,lw=3,label='Case–control sample')
    ax.annotate('',(0,-1+delta),(0,-1),arrowprops={'arrowstyle':'<->','color':INK,'lw':2})
    ax.text(.12,-.55,r'$\Delta$',fontsize=20)
    ax.text(.48,.91,r'$\Delta=\log(s_1/s_0)$',transform=ax.transAxes,fontsize=20)
    ax.scatter([0,0],[-1,-1+delta],color=[TEAL,OCHRE],s=50,zorder=5)
    ax.set(xlabel='Predictor x',ylabel='Log odds');ax.legend(frameon=False,loc='upper left');save(fig,'case-control-log-odds')
    checks['case_control_log_odds_shift']=float(delta)
    (DATA/'summary.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Built/refined assessed diagrams, conditional intervals, linked tuning, and PCA geometry.')
