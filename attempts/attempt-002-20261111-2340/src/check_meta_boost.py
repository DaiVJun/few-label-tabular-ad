"""Synthetic qualification of source-boosting offset, not a target task."""
import json
import numpy as np
import torch
torch.set_num_threads(4)
import lightgbm as lgb
from scipy.special import expit
from pathlib import Path
A=Path(__file__).resolve().parents[1]
rng=np.random.default_rng(20261112);X=rng.normal(size=(256,2));y=(X[:,0]+.5*X[:,1]>0).astype(int);base=.8*X[:,0]
data=lgb.Dataset(X,label=y,init_score=base)
model=lgb.train({"objective":"binary","num_leaves":3,"min_data_in_leaf":20,"verbosity":-1,"num_threads":4,"deterministic":True,"force_col_wise":True},
                data,num_boost_round=1,keep_training_booster=True)
internal=model._Booster__inner_predict(data_idx=0)
replayed=expit(base+model.predict(X,raw_score=True))
error=float(np.abs(internal-replayed).max());assert error<1e-12,error
(A/"evidence/meta-init-score-interface.json").write_text(json.dumps({"synthetic_not_target_task":True,
    "engineering_fits":2,"boosting_rounds_per_engineering_fit":1,"initial_fixture_repair":"locked4.7 private cache method requires keyword data_idx",
    "source":"LightGBM4.7.0 official API read online; pinned sklearn/basic original code and license saved; website HTML download403",
    "internal_training_probability_vs_base_plus_external_raw_margin_max_error":error,
    "init_score_supplied_during_training_and_base_added_during_prediction":True,"evaluation_read":False,"target_updates":0},indent=2)+"\n")
print("META_OFFSET_QUALIFIED",error,flush=True)
