"""v12 integrated model: camera evidence + fifth (blind-spot hazard) consequence head.

Everything here is opt-in through ``model.camera_evidence_v12.enabled``; with the block
absent or disabled the scorer constructs none of these modules and its forward is the
code_v11 forward (no parameters, no state-dict keys, no RNG draws).

Inputs (deployable, produced by code_vis ``st_entrygraph_lite.blind_spots.camera_features_for_sample``):
  sample["camera_hazard_pair"]            [N, M, 10] fp16 in [0, 1]
  sample["camera_hazard_pair_features"]   names, must equal CAMERA_PAIR_FEATURES
Privileged targets (training only, never model input):
  sample["aux_blindspot_pair"]            [N, M, 4] uint8, names AUX_PAIR_TARGETS
Optional targets (produced by the vis_v1 runs_b collector; used if present):
  sample["aux_blindspot_outcome"]         [N, M, 3] float: OUTCOME_FIELDS
  sample["aux_blindspot_outcome_mask"]    [N, M] bool (cells where the branch was rolled out)

Model pieces (``CameraEvidenceV12``):
  encoder       bias-free MLP over [features, available-flag] -> emb [N, M, emb_dim];
                an all-zero input (camera off / dropped) gives an exactly zero embedding.
  refiner       emb is fed to PairGridRefiner.extra_in (zero-init) -> evidence channels of the
                pair-grid decision refiner.
  score readout bias-free, zero-init: delta = out([u, u * tanh(W LN(score_mid))]), u = GELU(A emb);
                additive score correction, exactly zero when the camera is off.
  hazard head   fifth consequence head on [score_mid (detached by default), emb]; predicts
                HAZARD_CHANNELS logits (+ OUTCOME_FIELDS regressions).  hazard_cost =
                sum_k c_k sigmoid(logit_k) + sum_k c'_k softplus(outcome_k) / scale_k >= 0 and the
                score gets  - w * hazard_cost  with w >= 0 (straight-through clamp of a raw
                parameter initialised at 0): more predicted hazard never increases the score.
  dropout       per-sample camera dropout (all features + flag zeroed) when the trainer sets
                history_data["camera_dropout_active"]; uses its own python RNG so the global torch
                RNG stream (trunk dropout etc.) is untouched.
"""

from __future__ import annotations

import os
import random
import sys
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "camera_evidence_v12.v1"
# v13: the camera pair field is selectable (V13_CAMERA_FIELD, default = v12 field).  camera_mech_pair is the
# v12d four-mechanism feature set (transparent / negative / overhang / low), same width 10.
CAMERA_FIELD = os.environ.get("V13_CAMERA_FIELD", "camera_hazard_pair")
if CAMERA_FIELD not in {"camera_hazard_pair", "camera_mech_pair"}:
    raise ValueError(f"V13_CAMERA_FIELD must be camera_hazard_pair or camera_mech_pair, got {CAMERA_FIELD!r}")
CAMERA_KEY = CAMERA_FIELD
CAMERA_NAMES_KEY = CAMERA_FIELD + "_features"
AVAILABLE_KEY = "camera_hazard_available"
DROPOUT_FLAG_KEY = "camera_dropout_active"
# Must match code_vis simulation_habitat/python/st_entrygraph_lite/blind_spots.py
CAMERA_PAIR_FEATURES_V12 = (
    "line_max_glass", "line_max_table", "line_max_stairs", "line_max_geo", "line_seen_frac",
    "disk_max_glass", "disk_max_table", "disk_max_stairs", "disk_max_geo", "disk_seen_frac",
)
CAMERA_MECH_PAIR_FEATURES = (
    "line_max_transparent", "line_max_negative", "line_max_overhang", "line_max_low", "line_seen_frac",
    "disk_max_transparent", "disk_max_negative", "disk_max_overhang", "disk_max_low", "disk_seen_frac",
)
CAMERA_PAIR_FEATURES = CAMERA_MECH_PAIR_FEATURES if CAMERA_FIELD == "camera_mech_pair" else CAMERA_PAIR_FEATURES_V12
AUX_KEY = "aux_blindspot_pair"
AUX_NAMES_KEY = "aux_blindspot_pair_targets"
AUX_PAIR_TARGETS = ("line_has_contact_cell", "disk_has_contact_cell", "line_has_glass_cell", "target_truly_reachable")
HAZARD_CHANNELS = ("line_contact", "disk_contact", "line_glass", "unreachable")
OUTCOME_KEY = "aux_blindspot_outcome"
OUTCOME_MASK_KEY = "aux_blindspot_outcome_mask"
OUTCOME_FIELDS = ("collisions", "hazard_entries", "wasted_path_m")

DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "feature_dim": len(CAMERA_PAIR_FEATURES),
    "emb_dim": 32,
    "hidden": 64,
    "refiner_input": True,
    "score_readout": True,
    "dropout_p": 0.3,
    "dropout_seed": 12012,
    "missing_policy": "error",           # error | zero   (zero = explicit camera-off arm)
    "hazard_head": {
        "enabled": True,
        "hidden": 128,
        "detach_score_mid": True,
        "detach_hazard_cost_in_score": False,
        "camera_input": True,
        "cost_coefficients": [1.0, 0.5, 0.0, 1.0],     # per HAZARD_CHANNELS, >= 0
        "outcome_coefficients": [0.0, 0.0, 0.0],      # per OUTCOME_FIELDS, >= 0
        "outcome_scales": [1.0, 1.0, 5.0],
        "pos_weight": [1.0, 1.0, 1.0, 1.0],            # per HAZARD_CHANNELS, >= 1.0 (Bayesian debiased at readout)
        "prior_pos_rates": None,                       # optional 4 floats in (0, 1) for prior log-odds bias init
        "weight_init": 0.0,
        # v13: "ste" = v12 straight-through max(raw, 0) (raw init = weight_init);
        #      "softplus" = w = softplus(raw), raw init = softplus^-1(weight_init) so w starts at weight_init > 0
        "weight_param": "ste",
    },
    "camera_field": "camera_hazard_pair",
}


class CameraEvidenceMissingError(KeyError):
    pass


def resolve_config(raw: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    raw = dict(raw or {})
    hz = dict(cfg["hazard_head"])
    hz.update(dict(raw.pop("hazard_head", {}) or {}))
    unknown = sorted(set(raw) - set(cfg))
    if unknown:
        raise ValueError(f"unknown camera_evidence_v12 keys: {unknown}")
    cfg.update(raw)
    unknown_hz = sorted(set(hz) - set(DEFAULTS["hazard_head"]))
    if unknown_hz:
        raise ValueError(f"unknown camera_evidence_v12.hazard_head keys: {unknown_hz}")
    cfg["hazard_head"] = hz
    if str(cfg["camera_field"]) != CAMERA_FIELD:
        raise ValueError(f"model camera_field {cfg['camera_field']!r} != V13_CAMERA_FIELD {CAMERA_FIELD!r} "
                         "(train and serve must read the same camera field)")
    if str(hz["weight_param"]) not in {"ste", "softplus"}:
        raise ValueError("camera_evidence_v12.hazard_head.weight_param must be ste or softplus")
    if str(hz["weight_param"]) == "softplus" and float(hz["weight_init"]) <= 0.0:
        raise ValueError("softplus hazard weight needs weight_init > 0")
    if int(cfg["feature_dim"]) != len(CAMERA_PAIR_FEATURES):
        raise ValueError("camera_evidence_v12.feature_dim must match CAMERA_PAIR_FEATURES")
    if not 0.0 <= float(cfg["dropout_p"]) <= 1.0:
        raise ValueError("camera_evidence_v12.dropout_p must be in [0, 1]")
    if str(cfg["missing_policy"]) not in {"error", "zero"}:
        raise ValueError("camera_evidence_v12.missing_policy must be error or zero")
    for key, n in (("cost_coefficients", len(HAZARD_CHANNELS)), ("outcome_coefficients", len(OUTCOME_FIELDS)),
                   ("outcome_scales", len(OUTCOME_FIELDS)), ("pos_weight", len(HAZARD_CHANNELS))):
        vals = [float(v) for v in hz[key]]
        if len(vals) != n or any(v < 0 for v in vals):
            raise ValueError(f"camera_evidence_v12.hazard_head.{key} must be {n} non-negative numbers")
        if key == "outcome_scales" and any(v <= 0 for v in vals):
            raise ValueError("outcome_scales must be positive")
        if key == "pos_weight" and any(v < 1.0 for v in vals):
            raise ValueError("pos_weight must be >= 1.0 (unidirectional minority-class upweighting)")
    if hz.get("prior_pos_rates") is not None:
        priors = [float(v) for v in hz["prior_pos_rates"]]
        if len(priors) != len(HAZARD_CHANNELS) or any(not (0.0 < v < 1.0) for v in priors):
            raise ValueError(f"prior_pos_rates must be {len(HAZARD_CHANNELS)} floats strictly in (0, 1)")
    return cfg


def nonneg_ste(raw: torch.Tensor) -> torch.Tensor:
    """max(raw, 0) in the forward pass, identity gradient (a weight parked at 0 can still move)."""
    return raw + (raw.clamp_min(0.0) - raw).detach()


# --------------------------------------------------------------------------------------
# sample adapters (trainer side)
# --------------------------------------------------------------------------------------
def _pair_shape(sample: Mapping[str, Any]):
    for key in ("action_mask", "valid_mask"):
        v = sample.get(key)
        if v is not None:
            return tuple(torch.as_tensor(v).shape)
    return None


def has_camera(sample: Mapping[str, Any]) -> bool:
    return sample.get(CAMERA_KEY) is not None


def camera_inputs_from_sample(sample: Mapping[str, Any], *, synth_zero: bool = False) -> Dict[str, Any]:
    """history_data entries for the camera path; fails loudly when the field is missing."""
    shape = _pair_shape(sample)
    src = str((sample.get("meta") or {}).get("source", sample.get("snapshot_id", "<sample>")))
    value = sample.get(CAMERA_KEY)
    if value is None:
        if not synth_zero:
            raise CameraEvidenceMissingError(
                f"camera_evidence_v12 is enabled but sample {src} has no '{CAMERA_KEY}' "
                "(collect with code_vis BLIND_SPOT_CAMERA_FEATURES=1, or set V12_SYNTH_ZERO_CAMERA=1 / "
                "offline_training.v12.synth_zero_camera=true to train camera-off rows explicitly)")
        if shape is None or len(shape) != 2:
            raise ValueError(f"sample {src}: cannot infer [N,M] for synthetic zero camera features")
        return {CAMERA_KEY: torch.zeros(shape + (len(CAMERA_PAIR_FEATURES),), dtype=torch.float32),
                AVAILABLE_KEY: torch.tensor(False)}
    names = sample.get(CAMERA_NAMES_KEY)
    if names is not None and tuple(names) != CAMERA_PAIR_FEATURES:
        raise ValueError(f"sample {src}: camera feature names {list(names)} != {list(CAMERA_PAIR_FEATURES)}")
    t = torch.as_tensor(value).to(torch.float32)
    if t.dim() != 3 or t.shape[-1] != len(CAMERA_PAIR_FEATURES) or (shape is not None and tuple(t.shape[:2]) != shape):
        raise ValueError(f"sample {src}: {CAMERA_KEY} shape {tuple(t.shape)} incompatible with pairs {shape}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"sample {src}: {CAMERA_KEY} has non-finite values")
    return {CAMERA_KEY: t.clamp(0.0, 1.0), AVAILABLE_KEY: torch.tensor(True)}


def hazard_targets_from_sample(sample: Mapping[str, Any]) -> Optional[Dict[str, torch.Tensor]]:
    """Targets for HAZARD_CHANNELS (+ optional OUTCOME_FIELDS); None when the sample has none."""
    aux = sample.get(AUX_KEY)
    if aux is None:
        return None
    names = sample.get(AUX_NAMES_KEY)
    if names is not None and tuple(names) != AUX_PAIR_TARGETS:
        raise ValueError(f"aux_blindspot_pair_targets {list(names)} != {list(AUX_PAIR_TARGETS)}")
    a = torch.as_tensor(aux).to(torch.float32)
    tgt = torch.stack([a[..., 0], a[..., 1], a[..., 2], 1.0 - a[..., 3]], dim=-1)
    mask_v = sample.get("action_mask", sample.get("valid_mask"))
    mask = torch.as_tensor(mask_v, dtype=torch.bool) if mask_v is not None else torch.ones(a.shape[:2], dtype=torch.bool)
    out = {"targets": tgt, "mask": mask}
    oc = sample.get(OUTCOME_KEY)
    if oc is not None:
        ot = torch.as_tensor(oc).to(torch.float32)
        if ot.shape[-1] != len(OUTCOME_FIELDS):
            raise ValueError(f"{OUTCOME_KEY} must be [N,M,{len(OUTCOME_FIELDS)}]")
        onames = sample.get(OUTCOME_KEY + "_fields")
        if onames is not None and tuple(onames) != OUTCOME_FIELDS:
            raise ValueError(f"{OUTCOME_KEY}_fields {list(onames)} != {list(OUTCOME_FIELDS)}")
        om = sample.get(OUTCOME_MASK_KEY)
        om = torch.as_tensor(om, dtype=torch.bool) if om is not None else torch.ones(ot.shape[:2], dtype=torch.bool)
        out["outcome"] = ot
        out["outcome_mask"] = om & mask
    return out


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
class CameraEvidenceV12(nn.Module):
    def __init__(self, d_score_mid: int, cfg: Mapping[str, Any]):
        super().__init__()
        self.cfg = resolve_config(cfg)
        f = int(self.cfg["feature_dim"]) + 1  # + availability flag
        e, hdn = int(self.cfg["emb_dim"]), int(self.cfg["hidden"])
        self.emb_dim = e
        self.encoder = nn.Sequential(nn.Linear(f, hdn, bias=False), nn.GELU(), nn.Linear(hdn, e, bias=False))
        self.score_readout_enabled = bool(self.cfg["score_readout"])
        if self.score_readout_enabled:
            self.readout_cam = nn.Linear(e, hdn, bias=False)
            self.readout_ctx = nn.Sequential(nn.LayerNorm(d_score_mid), nn.Linear(d_score_mid, hdn))
            self.readout_out = nn.Linear(2 * hdn, 1, bias=False)
            nn.init.zeros_(self.readout_out.weight)
        hz = self.cfg["hazard_head"]
        self.hazard_enabled = bool(hz["enabled"])
        if self.hazard_enabled:
            self.hazard_detach = bool(hz["detach_score_mid"])
            self.detach_hazard_cost_in_score = bool(hz.get("detach_hazard_cost_in_score", False))
            self.hazard_camera_input = bool(hz["camera_input"])
            d_in = int(d_score_mid) + (e if self.hazard_camera_input else 0)
            k = len(HAZARD_CHANNELS) + len(OUTCOME_FIELDS)
            self.hazard_head = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, int(hz["hidden"])), nn.GELU(),
                                             nn.Linear(int(hz["hidden"]), int(hz["hidden"])), nn.GELU(),
                                             nn.Linear(int(hz["hidden"]), k))
            self.hazard_weight_param = str(hz["weight_param"])
            w0 = float(hz["weight_init"])
            raw0 = w0 if self.hazard_weight_param == "ste" else (w0 + float(torch.log(-torch.expm1(torch.tensor(-w0)))))
            self.hazard_weight_raw = nn.Parameter(torch.tensor(float(raw0)))
            self.register_buffer("cost_coefficients", torch.tensor([float(v) for v in hz["cost_coefficients"]]), persistent=False)
            self.register_buffer("outcome_coefficients", torch.tensor([float(v) for v in hz["outcome_coefficients"]]), persistent=False)
            self.register_buffer("outcome_scales", torch.tensor([float(v) for v in hz["outcome_scales"]]), persistent=False)
            self.register_buffer("pos_weight", torch.tensor([float(v) for v in hz["pos_weight"]]), persistent=False)
            if hz.get("prior_pos_rates") is not None:
                priors = torch.tensor([float(v) for v in hz["prior_pos_rates"]], dtype=torch.float32)
                # Weighted-BCE optimal logit is logit(pi) + log(pos_weight), so debiased readout starts at exact pi.
                init_bias = torch.log(priors / (1.0 - priors)) + torch.log(self.pos_weight)
                with torch.no_grad():
                    self.hazard_head[-1].bias[: len(HAZARD_CHANNELS)].copy_(init_bias)
        # runtime (non-structural) settings; the trainer may override and prints the result
        self.dropout_p = float(self.cfg["dropout_p"])
        self.missing_policy = str(os.environ.get("V12_CAMERA_MISSING_POLICY", self.cfg["missing_policy"]))
        if self.missing_policy not in {"error", "zero"}:
            raise ValueError("V12_CAMERA_MISSING_POLICY must be error or zero")
        if self.missing_policy != "error":
            print(f"[v12] WARNING camera missing_policy={self.missing_policy}: samples without "
                  f"'{CAMERA_KEY}' run camera-off (zeros)", file=sys.stderr, flush=True)
        self._rng = random.Random(int(self.cfg["dropout_seed"]))
        self.last_kept: Optional[bool] = None

    # ---- inputs -------------------------------------------------------------------
    def camera_block(self, history_data: Any, n: int, m: int, device, dtype) -> Dict[str, Any]:
        hd = history_data if isinstance(history_data, dict) else {}
        value = hd.get(CAMERA_KEY)
        if value is None:
            if self.missing_policy != "zero":
                raise CameraEvidenceMissingError(
                    f"camera_evidence_v12 enabled but history_data has no '{CAMERA_KEY}' "
                    "(refusing to zero-fill silently; set missing_policy=zero for a camera-off arm)")
            feats = torch.zeros((n, m, int(self.cfg["feature_dim"])), device=device, dtype=dtype)
            avail = False
        else:
            feats = torch.as_tensor(value, device=device).to(dtype)
            if tuple(feats.shape) != (n, m, int(self.cfg["feature_dim"])):
                raise ValueError(f"{CAMERA_KEY} shape {tuple(feats.shape)} != {(n, m, int(self.cfg['feature_dim']))}")
            avail = bool(torch.as_tensor(hd.get(AVAILABLE_KEY, True)).item())
        dropped = False
        if bool(hd.get(DROPOUT_FLAG_KEY, False)) and self.dropout_p > 0.0:
            dropped = self._rng.random() < self.dropout_p
        kept = bool(avail and not dropped)
        self.last_kept = kept
        flag = feats.new_full((n, m, 1), 1.0 if kept else 0.0)
        x = torch.cat([feats if kept else torch.zeros_like(feats), flag], dim=-1)
        return {"x": x, "emb": self.encoder(x), "kept": kept, "available": avail, "dropped": dropped}

    # ---- score terms -----------------------------------------------------------------
    def score_delta(self, emb: torch.Tensor, score_mid: torch.Tensor) -> torch.Tensor:
        if not self.score_readout_enabled:
            return emb.new_zeros(emb.shape[:2])
        u = F.gelu(self.readout_cam(emb))
        ctx = torch.tanh(self.readout_ctx(score_mid))
        return self.readout_out(torch.cat([u, u * ctx], dim=-1)).squeeze(-1)

    def hazard(self, emb: torch.Tensor, score_mid: torch.Tensor) -> Dict[str, torch.Tensor]:
        sm = score_mid.detach() if self.hazard_detach else score_mid
        inp = torch.cat([sm, emb.to(sm.dtype)], dim=-1) if self.hazard_camera_input else sm
        raw = self.hazard_head(inp)
        k = len(HAZARD_CHANNELS)
        logits, outcome_raw = raw[..., :k], raw[..., k:]
        pw = self.pos_weight.to(device=raw.device, dtype=raw.dtype)
        # Exact Bayesian debiasing: weighted BCE optimum is logit(P) + log(pos_weight).
        calibrated_logits = logits - torch.log(pw)
        calibrated_probs = torch.sigmoid(calibrated_logits)
        outcome = F.softplus(outcome_raw)
        cost = (calibrated_probs * self.cost_coefficients.to(device=raw.device, dtype=raw.dtype)).sum(-1)
        cost = cost + (outcome / self.outcome_scales.to(device=raw.device, dtype=raw.dtype) * self.outcome_coefficients.to(device=raw.device, dtype=raw.dtype)).sum(-1)
        return {
            "logits": logits,
            "calibrated_logits": calibrated_logits,
            "calibrated_probs": calibrated_probs,
            "pos_weight": pw,
            "outcome": outcome,
            "cost": cost,
            "weight": self.hazard_weight(),
        }

    def hazard_weight(self) -> torch.Tensor:
        if getattr(self, "hazard_weight_param", "ste") == "softplus":
            return F.softplus(self.hazard_weight_raw)
        return nonneg_ste(self.hazard_weight_raw)

    @staticmethod
    def hazard_score_term(cost: torch.Tensor, weight: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """-w * cost; w >= 0 and cost >= 0, so d score / d cost = -w <= 0 (monotone)."""
        term = -weight.to(cost.dtype) * cost
        if mask is not None:
            term = term * mask.to(cost.dtype)
        return term

    def runtime_settings(self) -> Dict[str, Any]:
        out = {"schema": SCHEMA, "dropout_p": self.dropout_p, "missing_policy": self.missing_policy}
        out.update({k: v for k, v in self.cfg.items()})
        if self.hazard_enabled:
            out["hazard_weight_now"] = float(self.hazard_weight().detach())
        return out


# --------------------------------------------------------------------------------------
# losses (trainer side)
# --------------------------------------------------------------------------------------
def hazard_losses(v12_out: Mapping[str, Any], sample: Mapping[str, Any], device) -> Optional[Dict[str, torch.Tensor]]:
    """BCE on the four hazard channels (+ Huber on optional outcomes) over valid pairs."""
    tg = hazard_targets_from_sample(sample)
    if tg is None or v12_out.get("hazard_logits") is None:
        return None
    logits = v12_out["hazard_logits"]
    t = tg["targets"].to(device=device, dtype=logits.dtype)
    mask = tg["mask"].to(device=device)
    if tuple(t.shape[:2]) != tuple(logits.shape[:2]):
        raise ValueError(f"aux_blindspot_pair {tuple(t.shape)} vs hazard logits {tuple(logits.shape)}")
    if not bool(mask.any()):
        return None
    pw = v12_out.get("hazard_pos_weight")
    if pw is not None:
        pw = torch.as_tensor(pw, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits[mask], t[mask], pos_weight=pw, reduction="none")  # [P, 4]
    out = {"bce": bce.mean(), "per_channel": bce.mean(0).detach()}
    with torch.no_grad():
        cal_p = v12_out.get("hazard_calibrated_probs")
        p = cal_p[mask] if cal_p is not None else torch.sigmoid(logits[mask])
        out["acc"] = ((p > 0.5).to(t.dtype) == t[mask]).to(torch.float32).mean()
        out["pos_rate"] = t[mask].mean()
    if "outcome" in tg and v12_out.get("hazard_outcome") is not None:
        om = tg["outcome_mask"].to(device=device)
        if bool(om.any()):
            pred = v12_out["hazard_outcome"]
            out["outcome_huber"] = F.smooth_l1_loss(pred[om], tg["outcome"].to(device=device, dtype=pred.dtype)[om])
    return out
