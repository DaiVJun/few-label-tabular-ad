"""Controls for historical adaptation, equal total label attenuation and sensitivity."""
import argparse
import json
import time

import numpy as np
import torch
import dual_score as core


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--panel",required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
    models={n:core.load_model(n) for n in ["native-state","zero-biased"]}
    previous=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"dual-evidence"/args.panel
    run=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"factorial"/args.panel
    for group in config["panels"][args.panel]:
        protocol=group["protocol"]
        for name in group["datasets"] or core.manifest(protocol)["datasets"]:
            out=run/protocol/name
            if (out/"receipt.json").exists():print("exists",name,flush=True);continue
            start=time.monotonic()
            x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
            teacher,folds=core.teacher_scores(x,previous/"teachers"/protocol/(name+".npz"))
            values={k:[] for k in config["studies"]["factorial"]["candidates"]}
            for c in cases:
                a=c["known_a"];mm=core.masks(a,teacher,folds);u=~np.isin(np.arange(len(x)),a)
                settings={"native-selected-half":(models["native-state"],mm["selected"],.5),
                    "native-random-half":(models["native-state"],mm["random"],.5),
                    "global-matched-dose":(models["zero-biased"],u,1-.5*mm["selected"].sum()/u.sum()),
                    "risk-tenth":(models["zero-biased"],core.masks(a,teacher,folds,.1)["selected"],.5),
                    "risk-three-tenths":(models["zero-biased"],core.masks(a,teacher,folds,.3)["selected"],.5),
                    "strength-quarter":(models["zero-biased"],mm["selected"],.25),
                    "strength-three-quarters":(models["zero-biased"],mm["selected"],.75)}
                for key,(model,mask,strength) in settings.items():
                    values[key].append(core.predict(model,x,q,a,mask,strength))
            with np.load(previous/protocol/name/"scores.npz",allow_pickle=False) as f:
                main_score=f["selected-half"];zero=f["zero-proxy"];random=f["random-half"]
            scores={k:np.stack(v) for k,v in values.items()}
            scores.update({"selected-half":main_score,"zero-proxy":zero,"random-half":random})
            assert all(v.shape==main_score.shape and np.isfinite(v).all() for v in scores.values())
            out.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(out/"scores.npz",**scores)
            (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"cases":cases,
                "seconds":time.monotonic()-start,"evaluation_read":False,"target_updates":0,
                "contexts":len(cases)*len(settings),"main_candidate_unchanged":True})+"\n")
            print("FACTORIAL",name,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":main()
