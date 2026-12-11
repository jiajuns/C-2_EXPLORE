"""Forward harness shared by the v12 tests and the v11 reference subprocess.

Builds the model inputs exactly the way TeacherTrainer._run_loader does (history via the
trainer's own _to_device_history on a stub, decision mask, explicit public-keep identity),
so the same code runs unchanged against code_v11 and code_v12.

CLI (used for the v11 reference):  python v12_harness.py CKPT OUT.pt SAMPLE [SAMPLE ...]
"""

from __future__ import annotations

import copy
import sys
from typing import Any, Dict, Mapping, Optional

import torch

from graph_scorer.model.scorer import CollaborativeScorer
from graph_scorer.training import teacher_trainer as tt
from graph_scorer.training import slim_v11


def load_sample(path: str) -> Dict[str, Any]:
    s = torch.load(path, map_location="cpu", weights_only=False)
    if slim_v11.is_slim(s):
        s = slim_v11.restore(s)
    s.setdefault("meta", {}).setdefault("source", str(path))
    return s


def build_model(ckpt: Mapping[str, Any], *, model_overrides: Optional[Mapping[str, Any]] = None,
                device: str = "cpu", seed: int = 0) -> CollaborativeScorer:
    cfg = copy.deepcopy(dict(ckpt["config"]))
    if model_overrides:
        cfg["model"] = dict(cfg.get("model") or {})
        cfg["model"].update(copy.deepcopy(dict(model_overrides)))
    torch.manual_seed(seed)
    model = CollaborativeScorer(config=cfg)
    res = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    bad_missing = [k for k in res.missing_keys
                   if not (k.startswith("camera_evidence_v12.") or k.startswith("pair_grid_refiner.extra_in"))]
    if bad_missing or res.unexpected_keys:
        raise RuntimeError(f"state dict mismatch missing={bad_missing[:8]} unexpected={res.unexpected_keys[:8]}")
    model.harness_config = cfg
    return model.to(device).eval()


def make_stub(model: CollaborativeScorer, device: str = "cpu", v12: Optional[Mapping[str, Any]] = None):
    cfg = tt.resolve_teacher_training_config(model.harness_config)
    stub = tt.TeacherTrainer.__new__(tt.TeacherTrainer)
    stub.config = cfg
    stub.device = torch.device(device)
    stub.model = model
    modes = tt.validate_training_target_modes(cfg)
    stub.consequence_target_modes = modes
    stub.travel_cost_target_mode = modes["travel_cost_target"]
    stub.communication_risk_target_mode = modes["communication_risk_target"]
    stub.scorer_ablation = tt.resolve_scorer_ablation(cfg)
    stub.spatial_only_forward = False
    stub._v12 = dict(v12) if v12 is not None else None
    return stub


def model_inputs(stub, sample: Mapping[str, Any]):
    model = stub.model
    graph_data = sample["graph_data"].to(stub.device)
    history = stub._to_device_history(sample)
    kwargs: Dict[str, Any] = {"history_data": history, "frontier_mask": None, "emit_aux": True,
                              "spatial_only": False, "private_reference_mask": None}
    if model.consequence_conditioned_score_head is not None or (
            model.aux_delta_opportunity_head.row_comparison_calibrator is not None):
        if bool(getattr(model, "physical_switch_explicit_public_keep_identity", False)) and sample.get("action_mask") is not None:
            dm = sample.get("action_mask")
        else:
            dm = sample.get("valid_mask")
        kwargs["decision_valid_mask"] = torch.as_tensor(dm, device=stub.device, dtype=torch.bool)
    if "physical_switch" in set(getattr(model, "active_aux_heads", ())) and bool(
            getattr(model, "physical_switch_explicit_public_keep_identity", False)):
        shape = tuple(torch.as_tensor(sample["action_mask"]).shape)
        identity = stub._physical_switch_identity_for_sample(sample, expected_shape=(int(shape[0]), int(shape[1])))
        kwargs["physical_switch_action_mask"] = identity.action_mask.to(stub.device, dtype=torch.bool)
        kwargs["public_keep_identity"] = identity.to(stub.device)
    return graph_data, kwargs


def forward(stub, sample):
    graph_data, kwargs = model_inputs(stub, sample)
    return stub.model(graph_data, **kwargs)


def main(argv):
    ckpt_path, out_path, samples = argv[0], argv[1], argv[2:]
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ck)
    stub = make_stub(model)
    res = {}
    with torch.no_grad():
        for p in samples:
            out = forward(stub, load_sample(p))
            res[p] = {"scores": out["scores"].detach().cpu(), "score_mid": out["score_mid"].detach().cpu()}
    torch.save(res, out_path)
    print("wrote", out_path, len(res))


if __name__ == "__main__":
    main(sys.argv[1:])
