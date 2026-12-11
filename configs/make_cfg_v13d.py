"""cfg for refiner_v12d (code_v13): v12c recipe + four-mechanism camera field + softplus hazard weight
(init 0.1, LR x10) + the four consequence heads trainable (their own aux losses) + 3 epochs, given seed."""
import sys, yaml
src, dst, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = yaml.safe_load(open(src))
ot = c["offline_training"]
ot["epochs"] = 3
ot["seed"] = seed
heads = ["aux_delta_opportunity_head.", "aux_travel_cost_residual_head.", "aux_comm_residual_head.", "aux_physical_switch_head."]
ot["train_only_head_prefixes"] = list(dict.fromkeys(list(ot.get("train_only_head_prefixes") or []) + heads))
lrm = dict(ot.get("optimizer_lr_multipliers") or {}); lrm["camera_evidence_v12.hazard_weight_raw"] = 10.0
ot["optimizer_lr_multipliers"] = lrm
cev = c["model"]["camera_evidence_v12"]
cev["camera_field"] = "camera_mech_pair"
hz = cev["hazard_head"]
hz["weight_param"] = "softplus"; hz["weight_init"] = 0.1
hz["outcome_coefficients"] = [0.25, 1.0, 0.1]
yaml.safe_dump(c, open(dst, "w"), sort_keys=False)
print("wrote", dst, "seed", seed, "train_only", ot["train_only_head_prefixes"])
