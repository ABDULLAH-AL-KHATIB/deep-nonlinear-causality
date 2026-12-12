"""
Reproducible synthetic validation study for deep-nonlinear-causality.
Run: python run_validation_study.py --replicates 30 --permutations 199 --output results
This script reports empirical rejection rates, not guaranteed nominal size/power.
The residual conditional null is approximate; interpret accordingly.
"""
from __future__ import annotations
import argparse, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import deepcausality
from deepcausality import ConditionalCausalityTest

def generate_dgp(scenario: str, seed: int, n: int = 400):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    x = np.zeros(n); y = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.50 * z[t-1] + rng.normal(scale=0.8)
        if scenario == "null":
            source_effect = 0.0
        elif scenario == "nonlinear":
            source_effect = 0.85 * np.tanh(x[t-1])
        elif scenario == "linear":
            source_effect = 0.55 * x[t-1]
        else:
            raise ValueError(scenario)
        y[t] = 0.35*y[t-1] + 0.30*z[t-1] + source_effect + rng.normal(scale=0.8)
    return y, x, z

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--replicates",type=int,default=30)
    ap.add_argument("--permutations",type=int,default=199)
    ap.add_argument("--n",type=int,default=400)
    ap.add_argument("--output",default="validation_results")
    ap.add_argument("--seed",type=int,default=20261212)
    ap.add_argument("--workers",type=int,default=1)
    a=ap.parse_args()
    if a.replicates < 1 or a.permutations < 20:
        raise ValueError("Use >=1 replicate and >=20 permutations for alpha=.05.")
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    records=[]
    for si,scenario in enumerate(("null","linear","nonlinear")):
        for r in range(a.replicates):
            seed=a.seed + si*100000 + r
            y,x,z=generate_dgp(scenario,seed,a.n)
            result=ConditionalCausalityTest(random_state=seed).run_test(
                y=y,x=x,z=z,lag=2,model_type="random_forest",test_size=.25,
                n_permutations=a.permutations,block_size=5,bootstrap_type="circular",
                conditional_null="residual",alpha=.05,n_jobs_perm=a.workers,
                n_estimators=100,max_depth=6,n_jobs=1)
            # Avoid bare "null": pandas treats it as NA by default when reading CSV.
            scenario_label = "null_dgp" if scenario == "null" else scenario
            records.append({"scenario":scenario_label,"replicate":r+1,"seed":seed,
                "p_value":float(result["p_value"]),"reject_5pct":bool(result["p_value"]<.05),
                "mse_restricted":float(result["mse_restricted"]),
                "mse_full":float(result["mse_full"]),
                "observed_statistic":float(result["observed_statistic"]),
                "n_train":int(result["n_train"]),"n_test":int(result["n_test"]),
                "lag":int(result["lag"]),"conditional_null":result.get("conditional_null","residual")})
            print(f"{scenario} {r+1}/{a.replicates}: p={result['p_value']:.4f}",flush=True)
    raw=pd.DataFrame(records); raw.to_csv(out/"replicate_results.csv",index=False)
    summary=(raw.groupby("scenario").agg(replicates=("reject_5pct","size"),
        rejection_rate=("reject_5pct","mean"),mean_p=("p_value","mean"),
        mean_statistic=("observed_statistic","mean"),
        mean_mse_restricted=("mse_restricted","mean"),mean_mse_full=("mse_full","mean")).reset_index())
    summary.to_csv(out/"scenario_summary.csv",index=False)
    meta={"package_version":deepcausality.__version__,"python":platform.python_version(),
          "numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__,
          "replicates":a.replicates,"permutations":a.permutations,"n":a.n,
          "seed":a.seed,"alpha":.05,"model":"random_forest",
          "null":"residual conditional block-resampling (approximate)"}
    (out/"environment.json").write_text(json.dumps(meta,indent=2))
    print(summary.to_string(index=False))
if __name__=="__main__": main()
