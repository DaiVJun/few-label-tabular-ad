"""Engineering check for binary-label mean and contrast operations, not a target task."""
import json,torch
from dual_score import load_model,ATTEMPT
model=load_model("native-state");enc=model.icl_predictor.y_encoder
labels=torch.tensor([[0.,0.,1.],[1.,1.,0.]],device="cuda")
enc.selection=None;base=enc(labels);other=enc(1-labels)
enc.selection=torch.tensor([True,False,False],device="cuda");enc.strength=.5;enc.center_offset=.5
after=enc(labels);error=(after[:,0]-(.75*base[:,0]+.25*other[:,0])).abs().max().item()
assert error<1e-6 and torch.equal(after[:,1:],base[:,1:])
enc.strength=0.;enc.center_offset=1.;unknown=enc(labels)
assert torch.equal(unknown[0,0],unknown[1,0]) and torch.equal(unknown[:,1:],base[:,1:])
enc.strength=1.;enc.center_offset=-.5;mean_only=enc(labels)
contrast_error=((mean_only[0,0]-mean_only[1,0])-(base[0,0]-base[1,0])).abs().max().item()
assert contrast_error<1e-6
enc.strength=.5;enc.center_offset=0.;enc.norm_match=True;normed=enc(labels)
target=.75*base[:,0]+.25*other[:,0]
norm_error=(normed[:,0].norm(dim=-1)-target.norm(dim=-1)).abs().max().item()
assert norm_error<1e-6 and torch.equal(normed[:,1:],base[:,1:])
enc.strength=1.;enc.center_offset=0.;enc.norm_match=False;original=enc(labels);assert torch.equal(original,base)
center=(enc.weight[:,0]+enc.weight[:,1])*.5+enc.bias;contrast=(enc.weight[:,0]-enc.weight[:,1])*.5
data={"checkpoint":"artifacts/models/tabicl-classifier-v2-20260212.ckpt","active_binary_slots":[0,1],
      "encoder_weight_shape":list(enc.weight.shape),"binary_code_norms":base[:,0].norm(dim=-1).tolist(),
      "soft_half_code_norms":target.norm(dim=-1).tolist(),"matched_norm_scales_by_code_slot":(target.norm(dim=-1)/base[:,0].norm(dim=-1)).tolist(),"center_norm":center.norm().item(),"contrast_norm":contrast.norm().item(),
      "center_to_contrast_ratio":(center.norm()/contrast.norm()).item(),"soft_encoder_equation_max_error":error,
      "mean_only_contrast_max_error":contrast_error,"a_vectors_unchanged":True,"class_flip_center_exact":True,
      "identity_exact":True,"norm_match_max_error":norm_error,"new_parameters":0,"evaluation_read":False,"synthetic_module_check_not_target_task":True}
(ATTEMPT/"evidence/label-geometry.json").write_text(json.dumps(data,indent=2)+"\n")
print(json.dumps(data),flush=True)
