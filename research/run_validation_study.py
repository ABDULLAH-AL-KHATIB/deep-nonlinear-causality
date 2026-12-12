"""Factorial Monte Carlo validation. Conditional residual resampling is approximate."""
from __future__ import annotations
import argparse,json,platform,hashlib
from pathlib import Path
import numpy as np,pandas as pd,sklearn,deepcausality
from deepcausality import ConditionalCausalityTest
NULLS=("null_iid","null_common_driver","null_autocorrelated_x","null_nonlinear_confounding")
ALTS=("linear","nonlinear")
def generate_dgp(scenario,seed,n=400,effect_strength=.55):
    if scenario not in (*NULLS,*ALTS): raise ValueError(f"Unknown scenario: {scenario}")
    r=np.random.default_rng(seed); z=np.zeros(n); x=np.zeros(n); y=np.zeros(n)
    for t in range(1,n):
        z[t]=.35*z[t-1]+r.normal()
        if scenario=="null_iid": x[t]=r.normal(); common=0.
        elif scenario=="null_common_driver": x[t]=.5*z[t-1]+r.normal(scale=.8); common=.3*z[t-1]
        elif scenario=="null_autocorrelated_x": x[t]=.65*x[t-1]+r.normal(scale=.8); common=.2*z[t-1]
        elif scenario=="null_nonlinear_confounding": x[t]=.65*np.tanh(z[t-1])+r.normal(scale=.8); common=.55*np.tanh(z[t-1])
        else: x[t]=.5*z[t-1]+r.normal(scale=.8); common=.3*z[t-1]
        source=effect_strength*x[t-1] if scenario=="linear" else effect_strength*np.tanh(x[t-1]) if scenario=="nonlinear" else 0.
        y[t]=.35*y[t-1]+common+source+r.normal(scale=.8)
    return y,x,z
def wilson(k,n):
    z=1.959963984540054; p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0.,c-h),min(1.,c+h)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--replicates",type=int,default=100); p.add_argument("--permutations",type=int,default=499)
    p.add_argument("--n-values",default="250,500,1000"); p.add_argument("--block-lengths",default="3,5,10")
    p.add_argument("--effect-strengths",default="0.25,0.55,0.85"); p.add_argument("--scenarios",default=",".join((*NULLS,*ALTS)))
    p.add_argument("--output",default="validation_results"); p.add_argument("--seed",type=int,default=20261212)
    p.add_argument("--workers",type=int,default=1); a=p.parse_args()
    ns=[int(v) for v in a.n_values.split(",")]; bs=[int(v) for v in a.block_lengths.split(",")]
    es=[float(v) for v in a.effect_strengths.split(",")]; scenarios=a.scenarios.split(",")
    if a.replicates<1 or a.permutations<20 or any(s not in (*NULLS,*ALTS) for s in scenarios): raise ValueError("Invalid run configuration")
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); rows=[]; cell=0
    for s in scenarios:
      for n in ns:
       for b in bs:
        for e in ([0.] if s in NULLS else es):
         cell+=1
         for rep in range(a.replicates):
          seed=a.seed+cell*100000+rep; y,x,z=generate_dgp(s,seed,n,e)
          q=ConditionalCausalityTest(random_state=seed).run_test(y=y,x=x,z=z,lag=2,model_type="random_forest",test_size=.25,n_permutations=a.permutations,block_size=b,bootstrap_type="circular",conditional_null="residual",alpha=.05,n_jobs_perm=a.workers,n_estimators=100,max_depth=6,n_jobs=1)
          rows.append(dict(scenario=s,n=n,block_length=b,effect_strength=e,replicate=rep+1,seed=seed,p_value=float(q["p_value"]),reject_5pct=bool(q["p_value"]<.05),mse_restricted=float(q["mse_restricted"]),mse_full=float(q["mse_full"])))
          print(s,n,b,e,rep+1,q["p_value"],flush=True)
    raw=pd.DataFrame(rows); raw.to_csv(out/"replicate_results.csv",index=False); keys=["scenario","n","block_length","effect_strength"]; sums=[]
    for key,g in raw.groupby(keys):
        k=int(g.reject_5pct.sum()); lo,hi=wilson(k,len(g)); sums.append(dict(zip(keys,key))|dict(replicates=len(g),rejections=k,rejection_rate=k/len(g),wilson_95_low=lo,wilson_95_high=hi,mean_p=g.p_value.mean(),mean_mse_restricted=g.mse_restricted.mean(),mean_mse_full=g.mse_full.mean()))
    pd.DataFrame(sums).to_csv(out/"scenario_summary.csv",index=False)
    meta=dict(package_version=deepcausality.__version__,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__,replicates_per_cell=a.replicates,permutations_per_replicate=a.permutations,sample_sizes=ns,block_lengths=bs,effect_strengths=es,scenarios=scenarios,seed=a.seed,alpha=.05,learner="random_forest",holdout=.25,lag=2,conditional_null="residual approximate",bootstrap="circular")
    (out/"environment.json").write_text(json.dumps(meta,indent=2))
    (out/"SHA256SUMS.txt").write_text("\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}" for f in sorted(out.iterdir()) if f.is_file() and f.name!="SHA256SUMS.txt")+"\n")
if __name__=="__main__": main()
