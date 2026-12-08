"""Aggregate fixed-method cohorts without mixing development with confirmation."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
A=Path(__file__).resolve().parents[1]
MAIN="foundation-state"
parser=argparse.ArgumentParser();parser.add_argument("--final",action="store_true");parser.add_argument("--reliable",action="store_true");args=parser.parse_args()
if args.reliable:MAIN="reliable-foundation-state"
source=[];cases=[]
for panel in ["development","confirmation","second-confirmation","fresh"]:
    folder=A/"results"/("reliability-gate" if args.reliable else "foundation-mechanism")/panel
    source.append(pd.read_csv(folder/"by-source.csv").assign(cohort="development-42" if args.reliable else "development-36",panel=panel))
    cases.append(pd.read_csv(folder/"by-case.csv").assign(cohort="development-42" if args.reliable else "development-36",panel=panel))
for panel,cohort in [("foundation-confirmation","confirmation-6"),("foundation-extension","extension-12")]:
    if args.reliable:cohort="development-42" if panel=="foundation-confirmation" else "confirmation-12"
    folder=A/"results"/("reliability-gate" if args.reliable else "foundation-validation")/panel
    if not (folder/"by-source.csv").exists():
        assert not args.final,panel
        continue
    source.append(pd.read_csv(folder/"by-source.csv").assign(cohort=cohort,panel=panel))
    cases.append(pd.read_csv(folder/"by-case.csv").assign(cohort=cohort,panel=panel))
source=pd.concat(source,ignore_index=True);cases=pd.concat(cases,ignore_index=True)
assert not source.duplicated(["protocol","dataset","method"]).any()
out=A/"results"/("reliability-summary" if args.reliable else "foundation-summary");out.mkdir(parents=True,exist_ok=True)
source.to_csv(out/"by-source.csv",index=False);cases.to_csv(out/"by-case.csv",index=False)
groups={key:group for key,group in source.groupby("cohort")}
if args.reliable:
    if "confirmation-12" in groups:groups["all-54-descriptive"]=source
elif "extension-12" in groups:
    groups["confirmation-18"]=source[source.cohort!="development-36"]
    groups["all-54-descriptive"]=source
rows=[]
for cohort,f in groups.items():
    for metric in ["global_ap","covered_ap","outside_ap","auroc"]:
        t=f.pivot(index=["protocol","dataset"],columns="method",values=metric)
        refs={k:t[k] for k in t.columns if k!=MAIN}
        refs["strongest-five"]=t[["tabicl","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]].max(axis=1)
        for reference,s in refs.items():
            delta=(t[MAIN]-s).dropna().to_numpy()
            if not len(delta):continue
            rng=np.random.default_rng(20261112)
            boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
            low,high=np.quantile(boot,[.025,.975])
            rows.append({"cohort":cohort,"metric":metric,"reference":reference,"sources":len(delta),
                         "wins":int((delta>1e-9).sum()),"ties":int((np.abs(delta)<=1e-9).sum()),
                         "mean_delta":delta.mean(),"median_delta":np.median(delta),
                         "source_bootstrap_low":low,"source_bootstrap_high":high})
pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
sensitivity=[]
for panel,cohort in [("foundation-confirmation","confirmation-6"),("foundation-extension","extension-12")]:
    folder=A/"results"/("reliability-gate-analysis" if args.reliable else "foundation-validation-analysis")/panel
    if args.reliable:cohort="opened-six-development" if panel=="foundation-confirmation" else "confirmation-12"
    file=folder/"fold-stability-by-source.csv"
    if not file.exists():continue
    f=pd.read_csv(file)
    baseline=source[(source.panel==panel)&source.method.isin(["tabicl","tabpfn3","tactic-noisy"])].pivot(index=["protocol","dataset"],columns="method",values="global_ap")
    for variant,g in f.groupby("variant"):
        score=g.set_index(["protocol","dataset"]).global_ap
        for ref in baseline:
            delta=score-baseline[ref]
            sensitivity.append({"cohort":cohort,"variant":variant,"reference":ref,"sources":len(delta),"wins":int((delta>1e-9).sum()),"mean_delta":delta.mean()})
pd.DataFrame(sensitivity).to_csv(out/"fold-stability.csv",index=False)
print(pd.DataFrame(rows).loc[lambda f:(f.metric=="global_ap")&f.reference.isin(["tabicl","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy","random-state-ensemble","native-foundation-rank","foundation-state","reliable-member-ensemble","reliable-random-state","random-position-gate"])].to_string(index=False))
