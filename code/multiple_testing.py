# %% [markdown]
# # Activity M · Family-wise error and false discoveries
# These simulations use synthetic observations and known null hypotheses.
# Compare decision rules, then compute exact and sampled permutation tails.

# %%
from itertools import combinations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, norm, ttest_ind

rng = np.random.default_rng(31813)
output = Path("outputs/multiple-testing")
output.mkdir(parents=True, exist_ok=True)


def rejection_masks(pvalues, level):
    """Return decisions in the original hypothesis order along the final axis."""
    pvalues = np.asarray(pvalues)
    m = pvalues.shape[-1]
    order = np.argsort(pvalues, axis=-1, kind="stable")
    ordered = np.take_along_axis(pvalues, order, axis=-1)
    rank = np.arange(1, m+1)
    ordered_holm = np.logical_and.accumulate(ordered <= level/(m+1-rank), axis=-1)
    last_bh = np.max(np.where(ordered <= level*rank/m, rank, 0), axis=-1, keepdims=True)
    holm = np.zeros_like(pvalues, dtype=bool)
    bh = np.zeros_like(holm)
    np.put_along_axis(holm, order, ordered_holm, axis=-1)
    np.put_along_axis(bh, order, rank <= last_bh, axis=-1)
    return {"Per-test":pvalues<=level, "Bonferroni":pvalues<=level/m, "Holm":holm, "BH":bh}


def save_figure(fig, filename):
    fig.savefig(output/filename, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


# %% [markdown]
# ## Step-down and step-up decisions by hand
# The BH rule includes an early sorted value above its own cutoff if a later
# rank passes. Check the reordered decisions and compare BH with SciPy.
# The example values below are synthetic.

# %%
example = np.array([.80,.014,.032,.018])
decisions = rejection_masks(example,.05)
np.testing.assert_array_equal(decisions["BH"], false_discovery_control(example,method="bh")<=.05)
np.testing.assert_array_equal(decisions["Holm"], [False,False,False,False])
np.testing.assert_array_equal(decisions["BH"], [False,True,True,True])
print(pd.DataFrame({"p":example,**decisions}).to_string(index=False))

# %% [markdown]
# ## Repeat a family of tests
# Each row is a new family of 80 tests. One experiment has only true nulls.
# Another has 12 independently simulated signals. For each rule, compute
# the probability of any false rejection and the expected false share by
# averaging their run-by-run values.

# %%
replications = 16000
family_size = 80
alpha = .05
signal = np.arange(family_size) < 12
all_null = rng.random((replications,family_size))
mixed = 2*norm.sf(np.abs(rng.normal(loc=3.5*signal,size=(replications,family_size))))
records = []
for label,p,truth in [("All null",all_null,np.ones(family_size,dtype=bool)),
                      ("12 signals",mixed,~signal)]:
    decisions = rejection_masks(p,alpha)
    for method,reject in decisions.items():
        rejections = reject.sum(axis=1)
        false = reject[:,truth].sum(axis=1)
        fdp = false/np.maximum(rejections,1)
        records.append({
            "setting":label,"procedure":method,"fwer":float(np.mean(false>0)),
            "fdr":float(fdp.mean()),"mean_rejections":float(rejections.mean()),
            "mean_false_rejections":float(false.mean()),
        })

rates = pd.DataFrame(records)
rates.to_csv(output/"error-rates.csv",index=False)
expected_uncorrected = 1-(1-alpha)**family_size
all_null_rates = rates[rates.setting=="All null"]
np.testing.assert_allclose(all_null_rates.fdr, all_null_rates.fwer)
assert abs(all_null_rates.iloc[0].fwer-expected_uncorrected)<.01
print(rates.round(4).to_string(index=False))

fig,axes=plt.subplots(1,2,figsize=(8.8,3.75),layout="constrained",sharey=True)
for ax,(setting,rows) in zip(axes,rates.groupby("setting",sort=False)):
    x=np.arange(len(rows))
    ax.bar(x-.17,rows.fwer,width=.33,color="#367895",label="FWER")
    ax.bar(x+.17,rows.fdr,width=.33,color="#c4774b",label="FDR")
    ax.axhline(alpha,color="#53686c",linestyle="--")
    ax.set(xticks=x,xticklabels=rows.procedure,title=setting,ylim=(0,1.05))
axes[0].set_ylabel("Estimated error rate")
axes[1].legend(frameon=False)
save_figure(fig,"family-error-rates.svg")

# %% [markdown]
# ## Exact and sampled label permutations
# Treat the observations as exchangeable under a two-group null. Preserve both
# group sizes and recompute the pooled standard error each time. Enumerate
# distinct assignments for the exact calculation, or sample label assignments
# at random and include the observed arrangement in the Monte Carlo tail.

# %%
x=np.array([.2,1.1,-.2,.7])
y=np.array([1.4,1.8,2.0,.9])
pool=np.r_[x,y]
nx=len(x)


def pooled_stat(group_x,group_y):
    sx,sy=np.var(group_x,ddof=1),np.var(group_y,ddof=1)
    df=len(group_x)+len(group_y)-2
    pooled=((len(group_x)-1)*sx+(len(group_y)-1)*sy)/df
    return (group_x.mean()-group_y.mean())/np.sqrt(pooled*(1/len(group_x)+1/len(group_y)))


def relabeled(indices):
    mask=np.zeros(len(pool),dtype=bool)
    mask[np.asarray(indices)]=True
    return pooled_stat(pool[mask],pool[~mask])


observed=pooled_stat(x,y)
np.testing.assert_allclose(observed,ttest_ind(x,y,equal_var=True).statistic)
assignment_set=list(combinations(range(len(pool)),nx))
exact=np.array([relabeled(selection) for selection in assignment_set])
absolute_cutoff=abs(observed)-1e-12
extreme_exact=int(np.count_nonzero(np.abs(exact)>=absolute_cutoff))
b=4999
draws=exact[rng.integers(0,len(exact),size=b)]
extreme_mc=int(np.count_nonzero(np.abs(draws)>=absolute_cutoff))
p_exact=extreme_exact/len(exact)
p_mc=(1+extreme_mc)/(b+1)
assert len(exact)==70 and abs(p_mc-p_exact)<.02
pd.DataFrame({"pooled_t":exact,"in_two_sided_tail":np.abs(exact)>=absolute_cutoff}).to_csv(
    output/"exact-permutation.csv",index=False)

fig,ax=plt.subplots(figsize=(6.7,3.6),layout="constrained")
ax.hist(exact,bins=18,color="#9dbdc1",edgecolor="white",label="70 assignments")
for side,label in [(-1,"Observed absolute cutoff"),(1,None)]:
    ax.axvline(side*abs(observed),color="#a85932",lw=2,label=label)
ax.set(xlabel="Pooled two-sample statistic",ylabel="Assignment count")
ax.legend(frameon=False)
save_figure(fig,"permutation-tail.svg")

summary={
    "family_size":family_size,
    "replications":replications,
    "all_null_uncorrected_fwer_theory":float(expected_uncorrected),
    "all_null_uncorrected_fwer_simulated":float(all_null_rates.iloc[0].fwer),
    "observed_statistic":float(observed),
    "exact_assignments":len(exact),
    "exact_extreme":extreme_exact,
    "exact_p_value":float(p_exact),
    "sampled_assignments":b,
    "monte_carlo_plus_one_p_value":float(p_mc),
}
(output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
