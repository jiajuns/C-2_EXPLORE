"""v12 trainer helpers: resolved switches (config + explicit env overrides), switch report,
camera history inputs, hazard losses and a periodic per-term step log.

Every env override is resolved in one place (``resolve_v12_training``) and printed with its
source by ``switch_report`` at the top of train.log, so no switch can act silently.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional

import torch

from graph_scorer.model import camera_evidence_v12 as cev

# env var -> (config key, parser)
_ENV_OVERRIDES = {
    "V12_SYNTH_ZERO_CAMERA": ("synth_zero_camera", lambda v: v == "1"),
    "V12_HAZARD_LOSS_W": ("hazard_loss_weight", float),
    "V12_OUTCOME_LOSS_W": ("outcome_loss_weight", float),
    "V12_CAMERA_DROPOUT": ("camera_dropout_p", float),
    "V12_LOG_EVERY": ("log_every", int),
}
TRAIN_DEFAULTS = {
    "synth_zero_camera": False,     # samples without camera_hazard_pair -> explicit camera-off rows
    "hazard_loss_weight": 1.0,
    "outcome_loss_weight": 0.5,
    "camera_dropout_p": None,       # None = model config value
    "log_every": 50,
}
# env prefixes that change training behaviour somewhere in the trainer (printed verbatim)
REPORT_ENV_PREFIXES = ("BR_", "DUAL_", "TEACHER_", "V12_", "CAMERA_", "COLLECT_", "LITE_", "MAP_ONLY", "EXEC_",
                       "BLIND_SPOT", "CUDA_VISIBLE", "PYTHONPATH", "OMP_", "MKL_", "NICE")


def resolve_v12_training(config: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """None when the config has no ``offline_training.v12`` block and camera is off (v11 path)."""
    model_cfg = dict(config.get("model") or {})
    cam_cfg = dict(model_cfg.get("camera_evidence_v12") or {})
    raw = (config.get("offline_training") or {}).get("v12")
    if raw is None and not bool(cam_cfg.get("enabled", False)):
        return None
    out = dict(TRAIN_DEFAULTS)
    src = {k: "default" for k in out}
    unknown = sorted(set(raw or {}) - set(out))
    if unknown:
        raise ValueError(f"unknown offline_training.v12 keys: {unknown}")
    for k, v in dict(raw or {}).items():
        out[k] = v
        src[k] = "config"
    for env_key, (key, parse) in _ENV_OVERRIDES.items():
        if env_key in os.environ and os.environ[env_key] != "":
            out[key] = parse(os.environ[env_key])
            src[key] = f"env {env_key}"
    out["camera_enabled"] = bool(cam_cfg.get("enabled", False))
    out["_source"] = src
    return out


def apply_runtime(model: Any, v12: Optional[Mapping[str, Any]]) -> None:
    mod = getattr(model, "camera_evidence_v12", None)
    if mod is None or v12 is None:
        return
    if v12.get("camera_dropout_p") is not None:
        p = float(v12["camera_dropout_p"])
        if not 0.0 <= p <= 1.0:
            raise ValueError("camera dropout must be in [0, 1]")
        mod.dropout_p = p


def switch_report(config: Mapping[str, Any], *, argv: Iterable[str] = (), config_path: Optional[str] = None,
                  env: Optional[Mapping[str, str]] = None) -> str:
    env = dict(os.environ if env is None else env)
    model_cfg = dict(config.get("model") or {})
    ot = dict(config.get("offline_training") or {})
    lines: List[str] = ["=" * 78, "[v12] SWITCHES (config + environment) -- read this before trusting the run"]
    lines.append(f"[v12] argv: {' '.join(argv)}")
    lines.append(f"[v12] config: {config_path}")
    flags = {
        "pair_grid_refiner_enabled": model_cfg.get("pair_grid_refiner_enabled", False),
        "pair_grid_refiner": model_cfg.get("pair_grid_refiner"),
        "consequence_conditioned_score_head_enabled": model_cfg.get("consequence_conditioned_score_head_enabled", False),
        "head_decision_layer_enabled": model_cfg.get("head_decision_layer_enabled", False),
        "camera_score_projection_enabled": model_cfg.get("camera_score_projection_enabled", False),
        "camera_seen_features_enabled": model_cfg.get("camera_seen_features_enabled", False),
        "active_aux_heads": model_cfg.get("active_aux_heads"),
        "camera_evidence_v12": cev.resolve_config(model_cfg.get("camera_evidence_v12"))
        if bool((model_cfg.get("camera_evidence_v12") or {}).get("enabled", False)) else {"enabled": False},
    }
    for k, v in flags.items():
        lines.append(f"[v12] model.{k} = {json.dumps(v, default=str)}")
    for k in ("epochs", "lr", "batch_size", "train_only_head_prefixes", "train_also_module_prefixes",
              "allow_new_head_prefixes", "ignore_spatial_targets", "freeze_backbone_epochs", "seed", "split_seed"):
        lines.append(f"[v12] offline_training.{k} = {json.dumps(ot.get(k), default=str)}")
    v12 = resolve_v12_training(config)
    if v12 is None:
        lines.append("[v12] offline_training.v12 = <absent>  (v11 behaviour, no v12 losses / logs)")
    else:
        for k, v in v12.items():
            if k != "_source":
                lines.append(f"[v12] v12.{k} = {v!r}   [{v12['_source'].get(k, 'derived')}]")
    lines.append(f"[v12] V12_CAMERA_MISSING_POLICY = {env.get('V12_CAMERA_MISSING_POLICY', '<unset>')}")
    for k in sorted(env):
        if k.startswith(REPORT_ENV_PREFIXES):
            lines.append(f"[v12] env {k}={env[k]}")
    lines.append("=" * 78)
    return "\n".join(lines)


def print_switch_report(config: Mapping[str, Any], **kw) -> None:
    print(switch_report(config, **kw), file=sys.stderr, flush=True)


def camera_history(sample: Mapping[str, Any], v12: Mapping[str, Any], device) -> Dict[str, Any]:
    inputs = cev.camera_inputs_from_sample(sample, synth_zero=bool(v12.get("synth_zero_camera", False)))
    return {k: v.to(device) for k, v in inputs.items()}


def add_v12_losses(losses: Dict[str, torch.Tensor], predictions: Mapping[str, Any], sample: Mapping[str, Any],
                   v12: Mapping[str, Any], device,
                   *, teacher_scores_override: Optional[torch.Tensor] = None) -> None:
    """Adds the hazard loss + optional Sinkhorn deep supervision to losses['total'] and logs every term."""
    out = predictions.get("camera_evidence_v12")
    ref = losses["total"]
    z = ref.detach() * 0.0
    keys = {"v12_hazard_bce": z, "v12_hazard_acc": z, "v12_hazard_pos_rate": z, "v12_hazard_supervised": z,
            "v12_outcome_huber": z, "v12_camera_kept": z, "v12_camera_available": z, "v12_hazard_weight": z,
            "v12_cam_delta_abs": z, "v12_hazard_term_abs": z, "v13_sinkhorn_deep_kl": z}
    keys.update({f"v12_hazard_bce_{name}": z for name in cev.HAZARD_CHANNELS})
    for k, v in keys.items():
        losses.setdefault(k, v)

    # Optional iterative auxiliary probe supervision (RAFT-style increasing discount gamma^(L-1-t),
    # unified teacher temperature tau_t=0.5, reading the exact active teacher_scores used by main CE/KL).
    w_deep = float(os.environ.get("V13_SINKHORN_DEEP_SUP", v12.get("sinkhorn_deep_sup_weight", 0.0)))
    probes = predictions.get("pair_grid_probe_logits")
    if w_deep > 0.0 and probes:
        t_raw = teacher_scores_override if teacher_scores_override is not None else sample.get("teacher_scores")
        m_raw = sample.get("action_mask", sample.get("valid_mask"))
        if t_raw is not None and m_raw is not None:
            t_sc = torch.as_tensor(t_raw, device=device, dtype=torch.float32)
            v_mk = torch.as_tensor(m_raw, device=device, dtype=torch.bool) & (t_sc > -1e8)
            if t_sc.dim() == 2 and tuple(t_sc.shape) == tuple(probes[0].shape) and bool(v_mk.any()):
                row_has_multi = v_mk.sum(dim=1) >= 2
                if bool(row_has_multi.any()):
                    tau_t = float(os.environ.get("V13_PROBE_TEACHER_TEMP", v12.get("teacher_temperature", 0.5)))
                    gamma = float(os.environ.get("V13_PROBE_DISCOUNT_GAMMA", "0.8"))
                    t_masked = (t_sc[row_has_multi] / max(tau_t, 1e-6)).masked_fill(~v_mk[row_has_multi], -1e9)
                    t_prob = torch.softmax(t_masked, dim=-1).detach()
                    deep_terms = []
                    for pl in probes:
                        pl_m = pl[row_has_multi].float().masked_fill(~v_mk[row_has_multi], -1e9)
                        log_q = torch.log_softmax(pl_m, dim=-1)
                        kl = (t_prob * (torch.log(t_prob.clamp_min(1e-8)) - log_q)).sum(dim=-1).mean()
                        deep_terms.append(kl)
                    if deep_terms:
                        n_p = len(deep_terms)
                        weights = torch.tensor(
                            [gamma ** (n_p - 1 - idx) for idx in range(n_p)],
                            device=device,
                            dtype=torch.float32,
                        )
                        weights = weights / weights.sum().clamp_min(1e-8)
                        deep_loss = (torch.stack(deep_terms) * weights).sum()
                        losses["total"] = losses["total"] + w_deep * deep_loss
                        losses["v13_sinkhorn_deep_kl"] = deep_loss.detach()

    if out is None:
        return
    losses["v12_camera_kept"] = ref.new_tensor(float(bool(out["camera_kept"])))
    losses["v12_camera_available"] = ref.new_tensor(float(bool(out["camera_available"])))
    losses["v12_cam_delta_abs"] = out["camera_score_delta"].detach().abs().mean()
    if out.get("hazard_weight") is not None:
        losses["v12_hazard_weight"] = out["hazard_weight"].detach().reshape(())
        losses["v12_hazard_term_abs"] = out["hazard_score_term"].detach().abs().mean()
    hz = cev.hazard_losses(out, sample, device)
    if hz is None:
        return
    w = float(v12.get("hazard_loss_weight", 1.0))
    losses["total"] = losses["total"] + w * hz["bce"]
    if "auxiliary_total" in losses:
        losses["auxiliary_total"] = losses["auxiliary_total"] + w * hz["bce"]
    losses["v12_hazard_bce"] = hz["bce"].detach()
    losses["v12_hazard_acc"] = hz["acc"].detach()
    losses["v12_hazard_pos_rate"] = hz["pos_rate"].detach()
    losses["v12_hazard_supervised"] = ref.new_tensor(1.0)
    for i, name in enumerate(cev.HAZARD_CHANNELS):
        losses[f"v12_hazard_bce_{name}"] = hz["per_channel"][i]
    if "outcome_huber" in hz:
        wo = float(v12.get("outcome_loss_weight", 0.5))
        losses["total"] = losses["total"] + wo * hz["outcome_huber"]
        losses["v12_outcome_huber"] = hz["outcome_huber"].detach()


class StepLog:
    """Running window mean of every loss term, logged every ``every`` steps."""

    def __init__(self, every: int, logger, tag: str):
        self.every, self.logger, self.tag = max(int(every), 0), logger, tag
        self.buf: Dict[str, List[float]] = defaultdict(list)
        self.n = 0

    def add(self, losses: Mapping[str, Any]) -> None:
        if self.every <= 0:
            return
        self.n += 1
        for k, v in losses.items():
            if torch.is_tensor(v) and v.numel() == 1:
                self.buf[k].append(float(v.detach().item()))
        if self.n % self.every == 0:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        means = {k: sum(v) / len(v) for k, v in sorted(self.buf.items()) if v}
        # supervised-only mean for the hazard terms (unsupervised rows contribute 0 to the raw mean)
        sup = means.get("v12_hazard_supervised", 0.0)
        if sup > 0:
            for k in list(means):
                if k.startswith(("v12_hazard_bce", "v12_hazard_acc", "v12_hazard_pos_rate")):
                    means[k + "|sup"] = means[k] / sup
        txt = " ".join(f"{k}={v:.5g}" for k, v in means.items())
        self.logger.info("[v12-step] %s step=%d window=%d %s", self.tag, self.n, len(next(iter(self.buf.values()))), txt)
        self.buf.clear()
