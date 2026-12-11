#!/usr/bin/env python3
"""
生成中文正式学术论文三线表（Markdown + LaTeX booktabs .tex + HTML -> PDF）：
  - 标准中文期刊/学位论文三线表格式：表题居中置于表上方（表 1 ~ 表 6b）
  - 两层分组规范中文表头（如：探索性能 | 盲区安全性）
  - 全部主对比表严格对标外部算法 vs 本文方法（零内部代号）
  - 思源宋体 / 宋体 + Times New Roman 数字混排，同组最优加粗
"""
import argparse
import glob
import json
import math
import os
import random
import re
import statistics
import sys
from typing import Dict, List, Optional, Sequence, Tuple

_GIT_SHA_FULL_RE = re.compile(r"^[0-9a-f]{40}$")
_GIT_SHA_PREFIX_RE = re.compile(r"^[0-9a-f]{7,40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_BASE = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) == "scripts" else _SCRIPT_DIR
ROOT = os.environ.get("C2_RESULTS_ROOT", os.path.join(_DEFAULT_BASE, "paper_results"))
OUT_MD = os.path.join(_DEFAULT_BASE, "paper_tables_final.md")
OUT_TEX = os.path.join(_DEFAULT_BASE, "paper_tables_final.tex")
OUT_HTML = os.path.join(_DEFAULT_BASE, "paper_tables_final.html")
OUT_JSON = os.path.join(_DEFAULT_BASE, "paper_tables_final_metrics.json")

# Default fail-closed validation guard: normal runs fail closed on any missing
# episode/seed, mismatched episode count across arms/seeds, or mismatched
# scene-index / scene-seed / initial-pose pairing. Pass --allow-incomplete to
# downgrade errors to stderr warnings explicitly.
STRICT_TABLE_VALIDATION = True

# Pre-committed, algorithm-independent HM3D Dev-16 scene indices.
DEV16_SCENE_INDICES: Tuple[int, ...] = (
    20, 25, 105, 135, 150, 155, 205, 210,
    250, 255, 330, 440, 475, 685, 720, 750,
)

# Pre-committed, algorithm-independent blind-spot evaluation scene lists for
# formal v6/v7 protocol (MP3D: 69/90, HM3D-val: 25/100, HSSD: 111/168 = 205 total).
# These subsets are fixed a priori by 3D blind-spot footprint + 3D .glb readiness
# and MUST NOT be dynamically inferred from any model's rollout outputs.
LEGACY_HSSD_103_SCENES: Tuple[str, ...] = (
    "i0001", "i0002", "i0006", "i0007", "i0008", "i0010", "i0011", "i0014",
    "i0015", "i0016", "i0017", "i0018", "i0019", "i0022", "i0023", "i0025",
    "i0026", "i0027", "i0028", "i0029", "i0030", "i0031", "i0032", "i0035",
    "i0037", "i0038", "i0039", "i0040", "i0041", "i0042", "i0043", "i0045",
    "i0046", "i0047", "i0048", "i0050", "i0053", "i0054", "i0059", "i0060",
    "i0061", "i0062", "i0063", "i0065", "i0068", "i0069", "i0070", "i0071",
    "i0072", "i0074", "i0075", "i0077", "i0079", "i0081", "i0082", "i0083",
    "i0084", "i0085", "i0087", "i0088", "i0089", "i0094", "i0095", "i0096",
    "i0097", "i0098", "i0099", "i0100", "i0101", "i0103", "i0107", "i0108",
    "i0109", "i0110", "i0111", "i0112", "i0113", "i0114", "i0115", "i0116",
    "i0117", "i0121", "i0123", "i0125", "i0126", "i0131", "i0132", "i0133",
    "i0134", "i0135", "i0136", "i0137", "i0138", "i0140", "i0141", "i0143",
    "i0144", "i0146", "i0148", "i0149", "i0152", "i0154", "i0155",
)
LEGACY_MP3D_LOCALE_69_SCENES: Tuple[str, ...] = (
    "i0000", "i0001", "i0002", "i0003", "i0004", "i0005", "i0007", "i0008",
    "i0009", "i0010", "i0011", "i0012", "i0013", "i0014", "i0015", "i0016",
    "i0018", "i0019", "i0022", "i0023", "i0024", "i0025", "i0026", "i0027",
    "i0028", "i0035", "i0036", "i0038", "i0039", "i0040", "i0042", "i0044",
    "i0045", "i0047", "i0049", "i0050", "i0051", "i0053", "i0054", "i0055",
    "i0056", "i0057", "i0059", "i0060", "i0061", "i0062", "i0063", "i0064",
    "i0065", "i0067", "i0068", "i0069", "i0070", "i0071", "i0073", "i0074",
    "i0075", "i0076", "i0077", "i0078", "i0079", "i0080", "i0082", "i0083",
    "i0085", "i0086", "i0087", "i0088", "i0089",
)
PRECOMMITTED_BLIND_SPOT_SCENES: Dict[str, Tuple[str, ...]] = {
    # Exact 69 MP3D 4-mechanism blindspot scenes indexed in ASCII-sorted trackB_pipeline/test_mp3d_panel.txt
    "mp3d": (
        "i0000", "i0001", "i0002", "i0003", "i0004", "i0005", "i0007", "i0008",
        "i0009", "i0010", "i0011", "i0012", "i0013", "i0014", "i0016", "i0018",
        "i0019", "i0020", "i0021", "i0025", "i0026", "i0027", "i0028", "i0029",
        "i0030", "i0031", "i0032", "i0033", "i0034", "i0035", "i0036", "i0037",
        "i0038", "i0039", "i0041", "i0042", "i0043", "i0044", "i0045", "i0046",
        "i0047", "i0048", "i0049", "i0051", "i0052", "i0053", "i0054", "i0055",
        "i0057", "i0058", "i0059", "i0064", "i0065", "i0066", "i0068", "i0070",
        "i0073", "i0074", "i0076", "i0077", "i0078", "i0080", "i0081", "i0082",
        "i0084", "i0085", "i0086", "i0088", "i0089",
    ),
    "hm3dval": (
        "i0000", "i0008", "i0013", "i0014", "i0015", "i0020", "i0021", "i0027",
        "i0029", "i0031", "i0032", "i0043", "i0044", "i0047", "i0048", "i0049",
        "i0053", "i0061", "i0062", "i0071", "i0076", "i0080", "i0090", "i0091",
        "i0094",
    ),
    "hssd": LEGACY_HSSD_103_SCENES + (
        "i0158", "i0161", "i0162", "i0163", "i0164", "i0165", "i0166", "i0167",
    ),
}


class TableValidationError(ValueError):
    """Raised when paper table inputs violate completeness or pairing invariants."""


class ValidationCollector:
    """Accumulates data provenance/completeness errors and fails closed in strict mode."""

    def __init__(self, strict: bool = STRICT_TABLE_VALIDATION) -> None:
        self.strict = strict
        self.issues: List[str] = []

    def record(self, table: str, arm: str, message: str) -> None:
        self.issues.append(f"[{table} | {arm}] {message}")

    def raise_if_failed(self) -> None:
        if not self.issues:
            return
        header = (
            f"Table provenance/completeness validation found {len(self.issues)} issue(s):\n"
            + "\n".join(f"  - {msg}" for msg in self.issues)
        )
        if self.strict:
            raise TableValidationError(
                header + "\nRefusing to generate paper tables in strict mode. "
                "Fix the underlying rollout data or pass --allow-incomplete to inspect partial tables."
            )
        print(f"[VALIDATION WARNING] {header}", file=sys.stderr)


def load_precommitted_blind_spot_scenes(
    json_path: Optional[str] = None,
) -> Dict[str, Tuple[str, ...]]:
    """Return pre-committed, algorithm-independent Table 2 scene lists."""
    if json_path is None:
        return PRECOMMITTED_BLIND_SPOT_SCENES
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, Tuple[str, ...]] = {}
    for ds in ("mp3d", "hm3dval", "hssd"):
        if ds not in raw or not isinstance(raw[ds], list) or not raw[ds]:
            raise TableValidationError(
                f"External blind-spot scene list {json_path} is missing non-empty key '{ds}'."
            )
        out[ds] = tuple(sorted(str(x) for x in raw[ds]))
    return out


def _normalize_scene_name(scene_field: object) -> str:
    s = str(scene_field or "").strip()
    if not s:
        return ""
    parent = os.path.basename(os.path.dirname(s))
    return parent or os.path.basename(s)


def _req_float(d: Dict[str, object], keys: Sequence[str], missing_out: List[str]) -> float:
    for k in keys:
        if k in d and d[k] is not None:
            v = float(d[k])
            if math.isfinite(v):
                return v
    missing_out.append("/".join(keys))
    return float("nan")


def extract_ep_record(
    path: str,
    *,
    strict_metrics: bool = True,
    require_blind_spot_metrics: bool = False,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    missing_metrics: List[str] = []
    if strict_metrics:
        cov = _req_float(d, ("true_coverage", "final_coverage"), missing_metrics)
        auc = _req_float(d, ("coverage_auc_pp",), missing_metrics)
        path_m = _req_float(d, ("path_length_m",), missing_metrics)
        sw = _req_float(d, ("target_switch_count",), missing_metrics)
    else:
        cov = float(d.get("true_coverage", d.get("final_coverage", 0.0)) or 0.0)
        auc = float(d.get("coverage_auc_pp", 0.0) or 0.0)
        path_m = float(d.get("path_length_m", 0.0) or 0.0)
        sw = float(d.get("target_switch_count", 0.0) or 0.0)
    r95 = 1.0 if (d.get("reached_95") if "reached_95" in d else (math.isfinite(cov) and cov >= 0.95)) else 0.0
    r90 = 1.0 if (d.get("reached_90") if "reached_90" in d else (math.isfinite(cov) and cov >= 0.90)) else 0.0
    bt = (d.get("blind_spot_metrics") or {}).get("total") or {}
    if require_blind_spot_metrics and strict_metrics:
        cstop = _req_float(bt, ("collision_stops",), missing_metrics)
        disab = _req_float(bt, ("robots_disabled",), missing_metrics)
        tlost = _req_float(bt, ("time_lost_s",), missing_metrics)
    else:
        cstop = float(bt.get("collision_stops", 0.0) or 0.0)
        disab = float(bt.get("robots_disabled", 0.0) or 0.0)
        tlost = float(bt.get("time_lost_s", 0.0) or 0.0)
    cstop_per_100m = (cstop * 100.0 / path_m) if (math.isfinite(cstop) and math.isfinite(path_m) and path_m > 1e-6) else float("nan")
    metrics = {
        "r95": r95 * 100.0,
        "r90": r90 * 100.0,
        "cov": cov * 100.0 if math.isfinite(cov) else float("nan"),
        "auc": auc,
        "path": path_m,
        "cstop": cstop,
        "disab": disab,
        "tlost": tlost,
        "sw": sw,
        "cstop_per_100m": cstop_per_100m,
    }
    robots_raw = d.get("robots")
    robots = int(robots_raw) if robots_raw is not None else None
    eval_seed_raw = d.get("eval_seed")
    eval_seed = int(eval_seed_raw) if eval_seed_raw is not None else None
    scene_idx_raw = d.get("scene_index")
    scene_index = int(scene_idx_raw) if scene_idx_raw is not None else None
    scene_seed_raw = d.get("scene_seed")
    scene_seed = int(scene_seed_raw) if scene_seed_raw is not None else None
    scene_name = _normalize_scene_name(d.get("scene"))
    initial_pose_sha256 = d.get("initial_pose_sha256")
    bsp = d.get("blind_spot_protocol") or {}
    online_prov = d.get("online_rgbd_provenance") or {}
    eff_rt = d.get("effective_runtime_protocol") or {}
    if not isinstance(eff_rt, dict):
        eff_rt = {}
    sensor_source = d.get("sensor_source")
    if sensor_source is None:
        if online_prov.get("strict_online_rgbd") is True:
            sensor_source = "strict_online_rgbd"
        elif bsp.get("online_rgbd_mode") is True:
            sensor_source = "strict_online_rgbd"
        elif bsp.get("vision_correction") not in (None, "none"):
            sensor_source = "disk_segcache"
    tag_blob = " ".join(str(x or "") for x in (path, d.get("lineage"), d.get("run_name"), d.get("model_path"))).lower()
    is_legacy_v12d = ("v12d" in tag_blob) or ("legacy_v12d" in tag_blob) or ("champion_pg" in tag_blob)
    raw_ckpt = (
        d.get("checkpoint_sha256")
        or d.get("model_checkpoint_sha256")
        or d.get("ncm_checkpoint_sha256")
        or d.get("owned_rl_checkpoint_sha256")
    )
    ckpt_sha = str(raw_ckpt).strip().lower() if isinstance(raw_ckpt, str) and raw_ckpt.strip() else None
    raw_git = d.get("git_commit")
    git_commit = str(raw_git).strip().lower() if isinstance(raw_git, str) and raw_git.strip() else None
    comm_lat_raw = d.get("comm_fixed_latency_ms")
    comm_loss_raw = d.get("comm_fixed_packet_loss_percent")
    def _is_finite_num_raw(v: object) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    if comm_lat_raw is None and comm_loss_raw is None:
        comm_mode = "analytic_default"
    elif (comm_lat_raw is None or _is_finite_num_raw(comm_lat_raw)) and (
        comm_loss_raw is None or _is_finite_num_raw(comm_loss_raw)
    ):
        comm_mode = "fixed_override"
    else:
        comm_mode = "invalid"
    bsp_kinds = tuple(sorted(str(x).strip().lower() for x in (bsp.get("kinds") or []) if str(x).strip()))
    prov = {
        "path": path,
        "robots": robots,
        "scorer": str(d.get("scorer") or "").strip().lower() or None,
        "eval_seed": eval_seed,
        "scene_index": scene_index,
        "scene_seed": scene_seed,
        "scene_name": scene_name,
        "initial_pose_sha256": initial_pose_sha256,
        "episode_key": (robots, eval_seed, scene_name),
        "pairing_sig": (scene_index, scene_seed, initial_pose_sha256),
        "missing_metrics": missing_metrics,
        "zero_path": (not math.isfinite(path_m)) or path_m <= 1e-6,
        "git_commit": git_commit,
        "eval_git_commit": str(d.get("eval_git_commit") or git_commit or "").strip().lower() or None,
        "model_training_git_commit": str(d.get("model_training_git_commit") or "").strip().lower() or None,
        "checkpoint_sha256": ckpt_sha,
        "sensor_source": sensor_source,
        "online_disk_segcache_reads": online_prov.get("disk_segcache_reads") if isinstance(online_prov, dict) else None,
        "online_frames_rendered": online_prov.get("frames_rendered") if isinstance(online_prov, dict) else None,
        "is_legacy_v12d": bool(is_legacy_v12d),
        "simulate_comm_delivery": d.get("simulate_comm_delivery"),
        "strict_map_delivery": d.get("strict_map_delivery"),
        "live_resource_belief": d.get("live_resource_belief"),
        "comm_mode": comm_mode,
        "comm_fixed_latency_ms": comm_lat_raw,
        "comm_fixed_packet_loss_percent": comm_loss_raw,
        "blind_spot_kinds": bsp_kinds,
        "vision_correction": str(bsp.get("vision_correction") or "none").strip().lower(),
        "risk_memory_mode": str(bsp.get("risk_memory_mode") or "none").strip().lower(),
        "online_rgbd_mode": bsp.get("online_rgbd_mode"),
        "switch_penalty_mode": (
            str(d.get("switch_penalty_mode")).strip().lower()
            if isinstance(d.get("switch_penalty_mode"), str) and str(d.get("switch_penalty_mode")).strip()
            else None
        ),
        "switch_penalty_const": d.get("switch_penalty_const"),
        "switch_penalty_alpha": d.get("switch_penalty_alpha"),
        "effective_runtime_protocol": eff_rt,
    }
    return metrics, prov


def extract_ep(path: str) -> Dict[str, float]:
    metrics, _ = extract_ep_record(path)
    return metrics


def agg_files(files: List[str]) -> Optional[Dict[str, float]]:
    if not files:
        return None
    rows = [extract_ep(p) for p in files]
    n = len(rows)
    keys = ["r95", "r90", "cov", "auc", "path", "cstop", "disab", "tlost", "sw", "cstop_per_100m"]
    out = {"n": n}
    for k in keys:
        out[k] = sum(r[k] for r in rows) / n
    return out


def agg_pattern(pat: str) -> Optional[Dict[str, float]]:
    return agg_files(sorted(glob.glob(pat)))


def agg_seeds(
    seed_dicts: List[Optional[Dict[str, float]]],
    *,
    expected_seeds: Optional[int] = None,
    strict: bool = False,
) -> Optional[Dict[str, float]]:
    missing = sum(1 for d in seed_dicts if d is None)
    valid = [d for d in seed_dicts if d is not None]
    if strict:
        if expected_seeds is not None and len(seed_dicts) != expected_seeds:
            raise TableValidationError(
                f"Expected {expected_seeds} training seeds, got {len(seed_dicts)}."
            )
        if missing > 0:
            raise TableValidationError(
                f"Missing {missing}/{len(seed_dicts)} training seed(s) during aggregation."
            )
        counts = {d["n"] for d in valid}
        if len(counts) > 1:
            raise TableValidationError(
                f"Mismatched episode counts across training seeds: {[d['n'] for d in valid]}."
            )
    if not valid:
        return None
    keys = ["r95", "r90", "cov", "auc", "path", "cstop", "disab", "tlost", "sw", "cstop_per_100m"]
    out = {"n": sum(d["n"] for d in valid), "n_seeds": len(valid)}
    for k in keys:
        vals = [d[k] for d in valid]
        out[k] = sum(vals) / len(vals)
        out[f"{k}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return out


# Required v7.11 inference protocol for all learned scorer arms (Tables 1-5, 7):
# neutral 3-D locked-shortcut debiasing + explicit constant 0.15 decoder hysteresis (alpha=1.0).
_LEARNED_DEBIAS_HYST_PROTO: Dict[str, object] = {
    "v13_debias_locked_shortcut": True,
    "switch_penalty_mode": "const",
    "switch_penalty_const": 0.15,
    "switch_penalty_alpha": 1.0,
}


def _is_strict_bool(v: object) -> bool:
    return isinstance(v, bool)


def _is_finite_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_effective_protocol(prov: Dict[str, object], expected: Dict[str, object]) -> List[str]:
    """Verify effective runtime protocol fields persisted inside each episode JSON (strict types & finiteness)."""
    errs: List[str] = []
    eff_rt = prov.get("effective_runtime_protocol") or {}
    if not isinstance(eff_rt, dict):
        eff_rt = {}
    for k, exp in expected.items():
        if k == "robots":
            act = prov.get("robots")
            if isinstance(act, bool) or not isinstance(act, int) or act != int(exp):
                errs.append(f"robots={act!r}!=expected({exp})")
        elif k == "scorer":
            allowed = {str(x).lower() for x in (exp if isinstance(exp, (tuple, list, set, frozenset)) else (exp,))}
            actual = str(prov.get("scorer") or "").lower()
            if actual not in allowed:
                errs.append(f"scorer={actual!r} not in {sorted(allowed)}")
        elif k in ("simulate_comm_delivery", "strict_map_delivery", "live_resource_belief"):
            act = prov.get(k)
            if not _is_strict_bool(act) or act is not bool(exp):
                errs.append(f"{k}={act!r}!=expected({bool(exp)!r})")
        elif k == "comm_mode":
            act_mode = prov.get("comm_mode")
            if act_mode != exp:
                errs.append(
                    f"comm_mode={act_mode!r}!=expected({exp!r}) "
                    f"(lat={prov.get('comm_fixed_latency_ms')!r}, loss={prov.get('comm_fixed_packet_loss_percent')!r})"
                )
        elif k in ("comm_fixed_latency_ms", "comm_fixed_packet_loss_percent"):
            act_raw = prov.get(k)
            if exp is None:
                if act_raw is not None:
                    errs.append(f"{k}={act_raw!r}!=expected(None)")
            else:
                if not _is_finite_number(act_raw) or abs(float(act_raw) - float(exp)) > 1e-3:
                    errs.append(f"{k}={act_raw!r}!=expected({float(exp)})")
        elif k == "blind_spot_enabled":
            kinds = tuple(prov.get("blind_spot_kinds") or ())
            if bool(exp):
                if kinds != ("drop", "glass", "low", "overhang"):
                    errs.append(f"blind_spot_kinds={kinds}!=4-mechanism full set")
            else:
                if len(kinds) != 0:
                    errs.append(f"blind_spot_kinds={kinds} expected empty for standard non-blindspot")
        elif k == "sensor_source":
            allowed = {str(x).lower() for x in (exp if isinstance(exp, (tuple, list, set, frozenset)) else (exp,))}
            actual = str(prov.get("sensor_source") or "").lower()
            if actual not in allowed:
                errs.append(f"sensor_source={actual!r} not in {sorted(allowed)}")
        elif k in ("vision_correction", "risk_memory_mode"):
            allowed = {str(x).lower() for x in (exp if isinstance(exp, (tuple, list, set, frozenset)) else (exp,))}
            actual = str(prov.get(k) or "none").lower()
            if actual not in allowed:
                errs.append(f"{k}={actual!r} not in {sorted(allowed)}")
        elif k == "switch_penalty_mode":
            allowed = {str(x).lower() for x in (exp if isinstance(exp, (tuple, list, set, frozenset)) else (exp,))}
            actual = str(prov.get("switch_penalty_mode") or "").lower()
            if actual not in allowed:
                errs.append(f"switch_penalty_mode={actual!r} not in {sorted(allowed)}")
        elif k in ("switch_penalty_const", "switch_penalty_alpha"):
            act_raw = prov.get(k)
            if not _is_finite_number(act_raw) or abs(float(act_raw) - float(exp)) > 1e-6:
                errs.append(f"{k}={act_raw!r}!=expected({float(exp)})")
        elif k in (
            "v13_node_pose_conf_feat",
            "v13_causal_lookahead",
            "v13_bayes_intervention",
            "v13_debias_locked_shortcut",
            "camera_features_active",
            "risk_memory_instantiated",
            "risk_memory_prior_only",
            "risk_memory_interactive_updates_enabled",
        ):
            if k not in eff_rt:
                errs.append(f"missing effective_runtime_protocol.{k} (expected {exp!r})")
            else:
                act = eff_rt[k]
                if not _is_strict_bool(act) or act is not bool(exp):
                    errs.append(f"effective_runtime_protocol.{k}={act!r}!=expected({bool(exp)!r})")
        else:
            if k not in eff_rt or eff_rt[k] != exp:
                errs.append(f"effective_runtime_protocol.{k}={eff_rt.get(k)!r}!=expected({exp!r})")
    return errs


def validate_and_agg_arm(
    files: Sequence[str],
    *,
    table: str,
    arm: str,
    expected_count: Optional[int],
    validator: ValidationCollector,
    expected_scene_indices: Optional[Sequence[int]] = None,
    allow_legacy: bool = False,
    expected_git_commit: Optional[str] = None,
    require_checkpoint_sha: bool = False,
    expected_checkpoint_sha256: Optional[str] = None,
    require_online_rgbd: bool = False,
    require_blind_spot_metrics: bool = False,
    expected_protocol: Optional[Dict[str, object]] = None,
    expected_model_git_commit: Optional[str] = None,
    checkpoint_provenance: Optional[Dict[str, Dict[str, object]]] = None,
) -> Tuple[Optional[Dict[str, float]], Dict[Tuple, Tuple]]:
    """Aggregate one arm's episodes while validating completeness, lineage, and effective protocol."""
    sorted_files = sorted(files)
    if expected_count is not None and len(sorted_files) != expected_count:
        validator.record(
            table,
            arm,
            f"episode count mismatch: found {len(sorted_files)}, expected {expected_count}.",
        )
    if not sorted_files:
        if expected_count is None:
            validator.record(table, arm, "no episode files matched.")
        return None, {}

    rows: List[Dict[str, float]] = []
    ep_map: Dict[Tuple, Tuple] = {}
    dup_keys: List[Tuple] = []
    missing_pose = 0
    missing_metric_eps = 0
    legacy_eps = 0
    missing_git_eps = 0
    bad_git_eps = 0
    missing_ckpt_eps = 0
    bad_ckpt_eps = 0
    non_online_eps = 0
    bad_proto_eps = 0
    bad_proto_examples: List[str] = []
    bad_model_git_eps = 0
    seen_scene_indices = set()
    exp_git_prefixes = (
        tuple(p.strip().lower() for p in str(expected_git_commit).split(",") if p.strip())
        if expected_git_commit
        else ()
    )
    exp_ckpt_norm = str(expected_checkpoint_sha256).strip().lower() if expected_checkpoint_sha256 else None
    exp_model_git_norm = str(expected_model_git_commit).strip().lower() if expected_model_git_commit else None

    for p in sorted_files:
        metrics, prov = extract_ep_record(
            p,
            strict_metrics=not allow_legacy,
            require_blind_spot_metrics=require_blind_spot_metrics,
        )
        rows.append(metrics)
        ekey = prov["episode_key"]
        psig = prov["pairing_sig"]
        if prov["missing_metrics"]:
            missing_metric_eps += 1
        if prov["is_legacy_v12d"]:
            legacy_eps += 1
        if not allow_legacy:
            gc = prov.get("git_commit")
            if not gc or not _GIT_SHA_FULL_RE.match(str(gc)):
                missing_git_eps += 1
            elif exp_git_prefixes and not any(str(gc).startswith(pref) for pref in exp_git_prefixes):
                bad_git_eps += 1
        if require_checkpoint_sha:
            ckpt = prov.get("checkpoint_sha256")
            if not ckpt or not _SHA256_HEX_RE.match(str(ckpt)):
                missing_ckpt_eps += 1
            elif exp_ckpt_norm and str(ckpt) != exp_ckpt_norm:
                bad_ckpt_eps += 1
            if exp_model_git_norm and not allow_legacy:
                mgit = prov.get("model_training_git_commit")
                if not mgit and isinstance(checkpoint_provenance, dict) and ckpt:
                    rec = checkpoint_provenance.get(str(ckpt)) or {}
                    if isinstance(rec, dict):
                        mgit = str(rec.get("training_git_commit") or rec.get("git_commit") or "").strip().lower() or None
                if not mgit or not _GIT_SHA_FULL_RE.match(str(mgit)) or not str(mgit).startswith(exp_model_git_norm):
                    bad_model_git_eps += 1
        if require_online_rgbd:
            reads = prov.get("online_disk_segcache_reads")
            frames = prov.get("online_frames_rendered")
            reads_ok = isinstance(reads, int) and not isinstance(reads, bool) and reads == 0
            frames_ok = isinstance(frames, int) and not isinstance(frames, bool) and frames > 0
            if prov.get("sensor_source") != "strict_online_rgbd" or not reads_ok or not frames_ok:
                non_online_eps += 1
        if expected_protocol and not allow_legacy:
            p_errs = _check_effective_protocol(prov, expected_protocol)
            if p_errs:
                bad_proto_eps += 1
                if len(bad_proto_examples) < 3:
                    bad_proto_examples.append("; ".join(p_errs))
        if prov["initial_pose_sha256"] is None:
            missing_pose += 1
        if prov["scene_index"] is not None:
            seen_scene_indices.add(prov["scene_index"])
        if ekey in ep_map:
            dup_keys.append(ekey)
        else:
            ep_map[ekey] = psig

    if missing_metric_eps > 0:
        validator.record(
            table,
            arm,
            f"{missing_metric_eps}/{len(sorted_files)} episodes are missing required performance metric field(s) (zero-filling forbidden).",
        )
    if legacy_eps > 0 and not allow_legacy:
        validator.record(
            table,
            arm,
            f"{legacy_eps}/{len(sorted_files)} episodes carry legacy v12d lineage (pass --allow-legacy only for historical archival inspection).",
        )
    if missing_git_eps > 0:
        validator.record(
            table,
            arm,
            f"{missing_git_eps}/{len(sorted_files)} episodes are missing valid 40-hex git_commit provenance.",
        )
    if bad_git_eps > 0:
        validator.record(
            table,
            arm,
            f"{bad_git_eps}/{len(sorted_files)} episodes do not match expected git_commit={expected_git_commit!r}.",
        )
    if missing_ckpt_eps > 0:
        validator.record(
            table,
            arm,
            f"{missing_ckpt_eps}/{len(sorted_files)} episodes are missing valid 64-hex checkpoint_sha256.",
        )
    if bad_ckpt_eps > 0:
        validator.record(
            table,
            arm,
            f"{bad_ckpt_eps}/{len(sorted_files)} episodes do not match expected checkpoint_sha256={expected_checkpoint_sha256!r}.",
        )
    if non_online_eps > 0:
        validator.record(
            table,
            arm,
            f"{non_online_eps}/{len(sorted_files)} vision episodes failed strict_online_rgbd provenance (require sensor_source='strict_online_rgbd', disk_segcache_reads==0, frames_rendered>0).",
        )
    if bad_proto_eps > 0:
        validator.record(
            table,
            arm,
            f"{bad_proto_eps}/{len(sorted_files)} episodes violated effective protocol contract (e.g. {bad_proto_examples[0]}).",
        )
    if bad_model_git_eps > 0:
        validator.record(
            table,
            arm,
            f"{bad_model_git_eps}/{len(sorted_files)} episodes failed model_training_git_commit lock (expected prefix {expected_model_git_commit!r} via episode field or --checkpoint-provenance-json).",
        )
    if dup_keys:
        validator.record(
            table,
            arm,
            f"duplicate episode key(s) detected ({len(dup_keys)} duplicates, e.g. {dup_keys[0]}).",
        )
    if missing_pose > 0:
        validator.record(
            table,
            arm,
            f"{missing_pose}/{len(sorted_files)} episodes are missing initial_pose_sha256.",
        )
    if expected_scene_indices is not None:
        exp_set = set(expected_scene_indices)
        if seen_scene_indices != exp_set:
            missing_idx = sorted(exp_set - seen_scene_indices)
            extra_idx = sorted(seen_scene_indices - exp_set)
            validator.record(
                table,
                arm,
                f"scene_index set mismatch (missing={missing_idx}, extra={extra_idx}).",
            )

    n = len(rows)
    keys = ["r95", "r90", "cov", "auc", "path", "cstop", "disab", "tlost", "sw", "cstop_per_100m"]
    out: Dict[str, float] = {"n": n}
    for k in keys:
        vals = [r[k] for r in rows if math.isfinite(r[k])]
        out[k] = (sum(vals) / len(vals)) if vals else float("nan")
    return out, ep_map


def aggregate_per_building(
    files: Sequence[str],
    *,
    strict_metrics: bool = True,
    require_blind_spot_metrics: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Aggregate episodes to ONE independent observation per building (prevents seed pseudo-replication)."""
    buckets: Dict[str, List[Dict[str, float]]] = {}
    for p in sorted(files):
        m, prov = extract_ep_record(
            p,
            strict_metrics=strict_metrics,
            require_blind_spot_metrics=require_blind_spot_metrics,
        )
        bkey = str(prov.get("scene_name") or prov.get("scene_index") or p)
        buckets.setdefault(bkey, []).append(m)
    keys = ["r95", "r90", "cov", "auc", "path", "cstop", "disab", "tlost", "sw"]
    out: Dict[str, Dict[str, float]] = {}
    for bkey, rows in sorted(buckets.items()):
        rec = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
        tot_path = sum(r["path"] for r in rows)
        tot_cstop = sum(r["cstop"] for r in rows)
        rec["cstop_per_100m"] = (
            (tot_cstop * 100.0 / tot_path)
            if (math.isfinite(tot_cstop) and math.isfinite(tot_path) and tot_path > 1e-6)
            else float("nan")
        )
        rec["n_zero_path_episodes"] = float(sum(1 for r in rows if (not math.isfinite(r["path"])) or r["path"] <= 1e-6))
        out[bkey] = rec
    return out


def paired_building_bootstrap_ci(
    arm_a_by_bldg: Dict[str, Dict[str, float]],
    arm_b_by_bldg: Dict[str, Dict[str, float]],
    metric: str,
    *,
    n_boot: int = 10000,
    seed: int = 20261208,
) -> Dict[str, float]:
    """Building-level paired Cluster Bootstrap 95% CI + two-sided paired Wilcoxon signed-rank p-value."""
    common = sorted(set(arm_a_by_bldg.keys()) & set(arm_b_by_bldg.keys()))
    if not common:
        raise TableValidationError(f"No common buildings between arms for paired metric {metric!r}")
    diffs: List[float] = []
    nonfinite_bldgs: List[str] = []
    for b in common:
        va = float(arm_a_by_bldg[b][metric])
        vb = float(arm_b_by_bldg[b][metric])
        d = va - vb
        if not (math.isfinite(va) and math.isfinite(vb) and math.isfinite(d)):
            nonfinite_bldgs.append(b)
        else:
            diffs.append(d)
    if nonfinite_bldgs:
        raise TableValidationError(
            f"Non-finite building values for paired metric {metric!r} in {len(nonfinite_bldgs)} building(s) "
            f"(e.g. {nonfinite_bldgs[:3]}); refusing to compute bootstrap CI/Wilcoxon p-value over NaN/Inf."
        )
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(int(seed))
    boot_means = []
    for _ in range(int(n_boot)):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo_idx = max(0, int(math.floor(0.025 * (n_boot - 1))))
    hi_idx = min(n_boot - 1, int(math.ceil(0.975 * (n_boot - 1))))
    # Paired Wilcoxon signed-rank two-sided p-value
    nz = [d for d in diffs if abs(d) > 1e-12]
    wilcoxon_p = 1.0
    if nz:
        try:
            from scipy.stats import wilcoxon as _sp_wilcoxon
            wilcoxon_p = float(_sp_wilcoxon(nz, alternative="two-sided").pvalue)
        except Exception:
            # Pure-Python normal approximation fallback for tied/non-zero signed ranks
            m = len(nz)
            order = sorted(range(m), key=lambda i: abs(nz[i]))
            ranks = [0.0] * m
            i = 0
            while i < m:
                j = i
                while j + 1 < m and abs(abs(nz[order[j + 1]]) - abs(nz[order[i]])) <= 1e-12:
                    j += 1
                avg_r = 0.5 * ((i + 1) + (j + 1))
                for k in range(i, j + 1):
                    ranks[order[k]] = avg_r
                i = j + 1
            w_plus = sum(ranks[idx] for idx, v in enumerate(nz) if v > 0.0)
            mu = m * (m + 1) / 4.0
            sigma = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
            z = abs(w_plus - mu) / max(sigma, 1e-12)
            wilcoxon_p = float(math.erfc(z / math.sqrt(2.0)))
    return {
        "n_buildings": int(n),
        "mean_diff": round(mean_diff, 4),
        "ci95_lo": round(boot_means[lo_idx], 4),
        "ci95_hi": round(boot_means[hi_idx], 4),
        "wilcoxon_p": round(wilcoxon_p, 6),
    }


def validate_and_agg_seeds(
    seed_file_lists: Sequence[Tuple[str, Sequence[str]]],
    *,
    table: str,
    arm: str,
    expected_seeds: int,
    expected_count_per_seed: int,
    validator: ValidationCollector,
    expected_scene_indices: Optional[Sequence[int]] = None,
    allow_legacy: bool = False,
    expected_git_commit: Optional[str] = None,
    require_checkpoint_sha: bool = False,
    expected_checkpoint_sha256_by_seed: Optional[Dict[str, str]] = None,
    require_online_rgbd: bool = False,
    require_blind_spot_metrics: bool = False,
    pairing_mode: str = "diagonal",
    expected_protocol: Optional[Dict[str, object]] = None,
    expected_model_git_commit: Optional[str] = None,
    checkpoint_provenance: Optional[Dict[str, Dict[str, object]]] = None,
) -> Tuple[Optional[Dict[str, float]], Dict[Tuple, Tuple]]:
    """Aggregate a multi-training-seed arm.

    pairing_mode='diagonal' (formal v6/v7 protocol): each training seed (s1, s2, s3) runs on
    its paired environment seed (env_0, env_1, env_2) over the exact same building set; their
    disjoint episode maps are merged into a 3xN union map that pairs 1-to-1 against the
    baseline's (env_0, env_1, env_2) episodes.
    pairing_mode='shared' (legacy archival mode): all training seeds share identical env seeds.
    """
    if pairing_mode not in ("diagonal", "shared"):
        raise ValueError(f"Unsupported pairing_mode={pairing_mode!r}")
    if len(seed_file_lists) != expected_seeds:
        validator.record(
            table,
            arm,
            f"training seed count mismatch: got {len(seed_file_lists)}, expected {expected_seeds}.",
        )

    seed_stats: List[Optional[Dict[str, float]]] = []
    seed_maps: List[Tuple[str, Dict[Tuple, Tuple]]] = []
    for seed_label, files in seed_file_lists:
        exp_ckpt = (
            expected_checkpoint_sha256_by_seed.get(seed_label)
            if isinstance(expected_checkpoint_sha256_by_seed, dict)
            else None
        )
        st, ep_map = validate_and_agg_arm(
            files,
            table=table,
            arm=f"{arm} ({seed_label})",
            expected_count=expected_count_per_seed,
            validator=validator,
            expected_scene_indices=expected_scene_indices,
            allow_legacy=allow_legacy,
            expected_git_commit=expected_git_commit,
            require_checkpoint_sha=require_checkpoint_sha,
            expected_checkpoint_sha256=exp_ckpt,
            require_online_rgbd=require_online_rgbd,
            require_blind_spot_metrics=require_blind_spot_metrics,
            expected_protocol=expected_protocol,
            expected_model_git_commit=expected_model_git_commit,
            checkpoint_provenance=checkpoint_provenance,
        )
        seed_stats.append(st)
        seed_maps.append((seed_label, ep_map))

    non_empty_counts = [(lbl, len(mp)) for lbl, mp in seed_maps]
    if len({c for _, c in non_empty_counts}) > 1:
        validator.record(
            table,
            arm,
            f"unequal episode counts across training seeds: {non_empty_counts}.",
        )

    if pairing_mode == "diagonal":
        # Diagonal 3-seed pairing: identical building coverage across seeds, disjoint env seeds,
        # merged union_map pairs 1-to-1 with baseline (env_0, env_1, env_2).
        union_map: Dict[Tuple, Tuple] = {}
        ref_bldg_label = None
        ref_bldgs = None
        for lbl, mp in seed_maps:
            if not mp:
                continue
            bldgs = {(k[0], k[2]) for k in mp.keys()}  # (robots, scene_name)
            if ref_bldgs is None:
                ref_bldg_label, ref_bldgs = lbl, bldgs
            elif bldgs != ref_bldgs:
                missing_b = sorted(ref_bldgs - bldgs)
                extra_b = sorted(bldgs - ref_bldgs)
                validator.record(
                    table,
                    f"{arm} ({lbl})",
                    f"diagonal building set mismatch vs '{arm} ({ref_bldg_label})' "
                    f"(missing={len(missing_b)}, extra={len(extra_b)}).",
                )
            overlap = sorted(set(union_map.keys()) & set(mp.keys()))
            if overlap:
                validator.record(
                    table,
                    f"{arm} ({lbl})",
                    f"diagonal training seeds overlap on {len(overlap)} episode key(s) (e.g. {overlap[0]}); "
                    f"expected distinct paired env_seed per training seed.",
                )
            union_map.update(mp)
        agg = agg_seeds(seed_stats, expected_seeds=None, strict=False)
        return agg, union_map

    ref_label = None
    ref_map: Dict[Tuple, Tuple] = {}
    for lbl, mp in seed_maps:
        if mp:
            ref_label, ref_map = lbl, mp
            break

    if ref_label is not None:
        for lbl, mp in seed_maps:
            if lbl == ref_label or not mp:
                continue
            validate_pairing_against_ref(
                mp,
                ref_map,
                table=table,
                arm=f"{arm} ({lbl})",
                ref_arm=f"{arm} ({ref_label})",
                validator=validator,
            )

    agg = agg_seeds(seed_stats, expected_seeds=None, strict=False)
    return agg, ref_map


def validate_pairing_against_ref(
    arm_map: Dict[Tuple, Tuple],
    ref_map: Dict[Tuple, Tuple],
    *,
    table: str,
    arm: str,
    ref_arm: str,
    validator: ValidationCollector,
) -> None:
    """Verify exact (robots, eval_seed, scene_name) keys and (scene_index, scene_seed, initial_pose_sha256) signatures."""
    if not ref_map or not arm_map:
        return
    ref_keys = set(ref_map.keys())
    arm_keys = set(arm_map.keys())
    missing_keys = sorted(ref_keys - arm_keys)
    extra_keys = sorted(arm_keys - ref_keys)
    if missing_keys or extra_keys:
        validator.record(
            table,
            arm,
            f"episode key set mismatch vs '{ref_arm}' "
            f"(missing={len(missing_keys)}, extra={len(extra_keys)}; "
            f"sample_missing={missing_keys[:2]}, sample_extra={extra_keys[:2]}).",
        )

    shared = sorted(ref_keys & arm_keys)
    mism_idx = 0
    mism_seed = 0
    mism_pose = 0
    sample_mismatch = None
    for k in shared:
        r_idx, r_seed, r_pose = ref_map[k]
        a_idx, a_seed, a_pose = arm_map[k]
        if a_idx != r_idx:
            mism_idx += 1
        if a_seed != r_seed:
            mism_seed += 1
        if a_pose != r_pose:
            mism_pose += 1
        if sample_mismatch is None and (a_idx != r_idx or a_seed != r_seed or a_pose != r_pose):
            sample_mismatch = (k, (r_idx, r_seed, str(r_pose)[:10]), (a_idx, a_seed, str(a_pose)[:10]))

    if mism_idx or mism_seed or mism_pose:
        validator.record(
            table,
            arm,
            f"paired episode provenance mismatch vs '{ref_arm}' across {len(shared)} shared episodes: "
            f"scene_index_mismatch={mism_idx}, scene_seed_mismatch={mism_seed}, "
            f"initial_pose_sha256_mismatch={mism_pose} (example={sample_mismatch}).",
        )


def validate_group_pairing(
    arm_maps: Sequence[Tuple[str, Dict[Tuple, Tuple]]],
    *,
    table: str,
    ref_arm: str,
    validator: ValidationCollector,
) -> None:
    """Validate every arm in a table group against an explicit canonical reference arm."""
    ref_map: Optional[Dict[Tuple, Tuple]] = None
    for name, mp in arm_maps:
        if name == ref_arm:
            ref_map = mp
            break
    if not ref_map:
        validator.record(
            table,
            ref_arm,
            "canonical reference arm has no loaded episodes; cannot verify cross-arm pairing.",
        )
        return
    for name, mp in arm_maps:
        if name == ref_arm:
            continue
        validate_pairing_against_ref(
            mp,
            ref_map,
            table=table,
            arm=name,
            ref_arm=ref_arm,
            validator=validator,
        )


def fmt_md(val: float, std: Optional[float] = None, dec: int = 2, bold: bool = False) -> str:
    s = f"{val:.{dec}f} ± {std:.{dec}f}" if (std is not None and std > 0) else f"{val:.{dec}f}"
    return f"**{s}**" if bold else s


def fmt_html(val: float, std: Optional[float] = None, dec: int = 2, bold: bool = False) -> str:
    if std is not None and std > 0:
        s = f"{val:.{dec}f}<span class='pm'>±{std:.{dec}f}</span>"
    else:
        s = f"{val:.{dec}f}"
    return f"<b>{s}</b>" if bold else s


def tex_esc(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
        .replace("↑", "$\\uparrow$")
        .replace("↓", "$\\downarrow$")
        .replace("±", "$\\pm$")
        .replace("σ", "$\\sigma$")
        .replace("×", "$\\times$")
    )


def fmt_tex(val: float, std: Optional[float] = None, dec: int = 2, bold: bool = False) -> str:
    if std is not None and std > 0:
        s = f"{val:.{dec}f} {{\\scriptsize$\\pm${std:.{dec}f}}}"
    else:
        s = f"{val:.{dec}f}"
    return f"\\textbf{{{s}}}" if bold else s


def best_indices(rows: List[Tuple[str, Dict[str, float]]], col: str, higher_better: bool = True) -> set:
    vals = [(i, r[1][col]) for i, r in enumerate(rows) if r[1] is not None]
    if not vals:
        return set()
    target = max(v for _, v in vals) if higher_better else min(v for _, v in vals)
    return {i for i, v in vals if abs(v - target) < 1e-4}


def build_table(
    table_id: str,
    caption: str,
    super_headers: Optional[List[Tuple[str, int]]],
    headers: List[str],
    col_specs: List[Tuple[str, int, Optional[bool]]],
    groups: List[Tuple[Optional[str], List[Tuple[str, Optional[Dict[str, float]], bool]]]],
    label: str,
    footnote: str = "",
    strict: bool = STRICT_TABLE_VALIDATION,
) -> Tuple[str, str, str]:
    ncols = len(headers)

    # ---- Markdown ----
    md = [f"**{table_id}  {caption}**", ""]
    md.append("| " + " | ".join(headers) + " |")
    md.append("| " + " | ".join([":---"] + [":---:" for _ in headers[1:]]) + " |")

    # ---- HTML ----
    html = [
        "<section class='tbl-block'>",
        f"<p class='paper-caption'><span class='tbl-num'>{table_id}</span>&emsp;{caption}</p>",
        "<table class='three-line'>",
        "<thead>",
    ]
    if super_headers:
        sh_cells = []
        for title, span in super_headers:
            if title:
                sh_cells.append(f"<th colspan='{span}' class='super-th'>{title}</th>")
            else:
                sh_cells.append(f"<th colspan='{span}' class='super-empty'></th>")
        html.append("<tr class='super-row'>" + "".join(sh_cells) + "</tr>")
    html.append("<tr>" + "".join(
        f"<th class='{'left' if i == 0 else 'num'}'>{h}</th>" for i, h in enumerate(headers)
    ) + "</tr></thead>")

    # ---- LaTeX ----
    col_align = "l" + "r" * (ncols - 1)
    tex = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{tex_esc(caption)}}}",
        f"\\label{{tab:{label}}}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\renewcommand{\\arraystretch}{1.15}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_align}}}",
        "\\toprule",
    ]
    if super_headers:
        sh_parts = []
        cmid_parts = []
        col_cursor = 1
        for title, span in super_headers:
            if title:
                sh_parts.append(f"\\multicolumn{{{span}}}{{c}}{{\\textbf{{{tex_esc(title)}}}}}")
                cmid_parts.append(f"\\cmidrule(lr){{{col_cursor}-{col_cursor + span - 1}}}")
            else:
                sh_parts.append(f"\\multicolumn{{{span}}}{{c}}{{}}")
            col_cursor += span
        tex.append(" & ".join(sh_parts) + " \\\\")
        tex.append(" ".join(cmid_parts))
    tex.append(" & ".join(f"\\textbf{{{tex_esc(h)}}}" for h in headers) + " \\\\")
    tex.append("\\midrule")

    # ---- Body ----
    for g_idx, (g_label, rows) in enumerate(groups):
        html.append("<tbody class='keep-group'>")
        if g_label:
            md.append(f"| *{g_label}* |" + " |" * (ncols - 1))
            cls = "group-row first-group" if g_idx == 0 else "group-row"
            html.append(f"<tr class='{cls}'><td colspan='{ncols}'>{g_label}</td></tr>")
            if g_idx > 0:
                tex.append("\\midrule")
            tex.append(f"\\multicolumn{{{ncols}}}{{l}}{{\\textit{{{tex_esc(g_label)}}}}} \\\\")

        plain_rows = [(name, st) for name, st, _ in rows]
        best_map = {
            key: (best_indices(plain_rows, key, hb) if hb is not None else set())
            for key, dec, hb in col_specs
        }

        for r_idx, (name, st, hl) in enumerate(rows):
            if st is None:
                if strict:
                    raise TableValidationError(
                        f"[{table_id} | {g_label or 'default'} | {name}] missing aggregated metrics (st is None)."
                    )
                continue
            md_cells = [f"**{name}**" if hl else name]
            html_cells = [f"<td class='left'>{'<b>' + name + '</b>' if hl else name}</td>"]
            tex_cells = [f"\\textbf{{{tex_esc(name)}}}" if hl else tex_esc(name)]

            for key, dec, hb in col_specs:
                val = st[key]
                std = st.get(f"{key}_std") if st.get("n_seeds", 1) > 1 else None
                is_best = r_idx in best_map[key]
                md_cells.append(fmt_md(val, std, dec=dec, bold=is_best))
                html_cells.append(f"<td class='num'>{fmt_html(val, std, dec=dec, bold=is_best)}</td>")
                tex_cells.append(fmt_tex(val, std, dec=dec, bold=is_best))

            md.append("| " + " | ".join(md_cells) + " |")
            tr_cls = " class='ours-row'" if hl else ""
            html.append(f"<tr{tr_cls}>" + "".join(html_cells) + "</tr>")
            if hl:
                tex.append("\\rowcolor{blue!6}")
            tex.append(" & ".join(tex_cells) + " \\\\")
        html.append("</tbody>")

    md.append("")
    if footnote:
        md.append(f"*注：{footnote}*")
        md.append("")
    html.append("</table>")
    if footnote:
        html.append(f"<p class='footnote'>注：{footnote}</p>")
    html.append("</section>")
    tex.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
    ])
    if footnote:
        tex.append(f"\\\\[2pt]\\raggedright\\footnotesize 注：{tex_esc(footnote)}")
    tex.extend(["\\end{table*}", ""])
    return "\n".join(md), "\n".join(html), "\n".join(tex)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate paper tables (Markdown/LaTeX/HTML/JSON) with strict provenance validation."
    )
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        default=False,
        help="Downgrade missing-episode, seed-count, and pose/scene-seed pairing errors to stderr warnings.",
    )
    ap.add_argument(
        "--validate-only",
        action="store_true",
        default=False,
        help="Run all provenance and completeness checks without writing output files.",
    )
    ap.add_argument(
        "--allow-legacy",
        action="store_true",
        default=False,
        help="Allow legacy v12d lineage/paths and missing git_commit/sensor_source fields (archival inspection only).",
    )
    ap.add_argument(
        "--expected-git-commit",
        type=str,
        default=None,
        help="Single frozen Git commit SHA/prefix enforced across all Ours, LOO ablations, and online RGB-D visual arms (required in strict formal mode).",
    )
    ap.add_argument(
        "--expected-lidar-git-commit",
        type=str,
        default=None,
        help="Optional single frozen Git commit SHA/prefix allowed ONLY for pure-CPU LiDAR non-Ours baselines when simulation/rule code is bit-identical to --expected-git-commit.",
    )
    ap.add_argument(
        "--expected-cpu-eval-git-commit",
        type=str,
        default=None,
        help="Optional single frozen Git commit SHA/prefix for pure-CPU non-online-RGB-D eval arms (Table 2 Ours, Table 3 pure-LiDAR Rule, Table 5 vc=none, Table 7 cross-domain) when diff vs --expected-git-commit is strictly confined to online 3D mesh loading (e.g. HSSD scene_instance.json).",
    )
    ap.add_argument(
        "--expected-model-git-commit",
        type=str,
        default=None,
        help="Optional frozen Git commit SHA/prefix recorded as model_training_git_commit inside checkpoints or --checkpoint-provenance-json (validated independently from eval --expected-git-commit).",
    )
    ap.add_argument(
        "--checkpoint-provenance-json",
        type=str,
        default=None,
        help="Optional JSON mapping 64-hex checkpoint_sha256 -> {training_git_commit, arm_key, ...} to bind model training commit independently of evaluation script commit.",
    )
    ap.add_argument(
        "--expected-table6-protocol-fingerprint",
        type=str,
        default=None,
        help="Pre-registered protocol fingerprint string enforced against Table 6 calibration JSON eval_protocol_fingerprint (required in strict --require-extended-tables mode).",
    )
    ap.add_argument(
        "--expected-checkpoints-json",
        type=str,
        default=None,
        help="Optional JSON mapping arm/seed keys (e.g. 'neuralcomapping', 'owned_rl_3r'..'owned_rl_10r', 'ours_v13:train_s1', 'loo_no_pair_grid:train_s1') to expected 64-hex SHA-256.",
    )
    ap.add_argument(
        "--require-extended-tables",
        action="store_true",
        default=False,
        help="Also enforce strict formal validation & generation for Table 3 (comm stress), Table 4 (LOO/latent-head ablations), Table 5 (SPCR+Lookahead staircase), Table 6 (offline calibration), and Table 7 (Radish/TartanAir cross-domain).",
    )
    ap.add_argument(
        "--table6-calibration-json",
        type=str,
        default=None,
        help="Path to offline Stage B3 validation/external calibration JSON for Table 6 (4 physical consequence heads + 4 debiased HazardHead AUPRC/AUROC/ECE/Brier channels).",
    )
    ap.add_argument(
        "--env-seeds",
        type=str,
        default="0,1,2",
        help="Comma-separated paired environment seeds for diagonal 3-seed protocol (default: 0,1,2).",
    )
    ap.add_argument(
        "--results-root",
        type=str,
        default=ROOT,
        help="Root directory of evaluation outputs (formal layout: <root>/ext_bs4/... and <root>/ext_std/...).",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional output directory for generated tables/metrics JSON (defaults to workspace root).",
    )
    ap.add_argument(
        "--blind-spot-scene-list-json",
        type=str,
        default=None,
        help="Optional path to an external pre-committed JSON mapping mp3d/hm3dval/hssd to sorted iXXXX scene IDs.",
    )
    return ap.parse_args(argv)


def _run_formal_tables(
    args: argparse.Namespace,
    validator: ValidationCollector,
    blind_spot_scenes: Dict[str, Tuple[str, ...]],
) -> None:
    """Formal v6/v7 protocol table generator: ZERO v12d paths, ZERO Dev16 primary tables,
    205 pre-committed blind-spot buildings (MP3D 69 + HM3D-val 25 + HSSD 111), 358 external
    standard buildings, diagonal 3-seed pairing, strict online RGB-D & commit/checkpoint locks.
    """
    strict = STRICT_TABLE_VALIDATION and not args.allow_incomplete
    expected_git = (args.expected_git_commit or "").strip().lower() or None
    expected_git_parts = [p.strip() for p in (expected_git or "").split(",") if p.strip()]
    if strict and (not expected_git_parts or not all(_GIT_SHA_PREFIX_RE.match(p) for p in expected_git_parts)):
        validator.record(
            "protocol_lock",
            "expected_git_commit",
            "strict formal table generation requires --expected-git-commit to be locked to valid 7-40 hex Git SHA(s).",
        )
    expected_lidar_git_raw = (getattr(args, "expected_lidar_git_commit", None) or "").strip().lower() or None
    if expected_lidar_git_raw is not None and not _GIT_SHA_PREFIX_RE.match(expected_lidar_git_raw):
        validator.record(
            "protocol_lock",
            "expected_lidar_git_commit",
            f"--expected-lidar-git-commit must be a single valid 7-40 hex Git SHA, got {expected_lidar_git_raw!r}.",
        )
    expected_lidar_git = expected_lidar_git_raw or expected_git
    expected_cpu_eval_git_raw = (getattr(args, "expected_cpu_eval_git_commit", None) or "").strip().lower() or None
    if expected_cpu_eval_git_raw is not None and not _GIT_SHA_PREFIX_RE.match(expected_cpu_eval_git_raw):
        validator.record(
            "protocol_lock",
            "expected_cpu_eval_git_commit",
            f"--expected-cpu-eval-git-commit must be a single valid 7-40 hex Git SHA, got {expected_cpu_eval_git_raw!r}.",
        )
    expected_cpu_eval_git = expected_cpu_eval_git_raw or expected_git
    expected_model_git = (getattr(args, "expected_model_git_commit", None) or "").strip().lower() or None
    if expected_model_git is not None and not _GIT_SHA_PREFIX_RE.match(expected_model_git):
        validator.record(
            "protocol_lock",
            "expected_model_git_commit",
            f"--expected-model-git-commit must be a single valid 7-40 hex Git SHA, got {expected_model_git!r}.",
        )
    ckpt_provenance: Dict[str, Dict[str, object]] = {}
    ckpt_prov_path = getattr(args, "checkpoint_provenance_json", None)
    if ckpt_prov_path:
        with open(ckpt_prov_path, "r", encoding="utf-8") as f:
            raw_cp = json.load(f)
        if not isinstance(raw_cp, dict):
            raise TableValidationError("--checkpoint-provenance-json must map 64-hex checkpoint_sha256 to metadata objects.")
        for k, v in raw_cp.items():
            kh = str(k or "").strip().lower()
            if _SHA256_HEX_RE.match(kh) and isinstance(v, dict):
                ckpt_provenance[kh] = v
    PURE_LIDAR_BASELINE_SLUGS = frozenset({
        "costutil", "auction", "rrt_assigner", "coexplore_rank",
        "hungarian_rule", "neuralcomapping", "owned_rl",
    })

    expected_ckpts: Dict[str, str] = {}
    REQUIRED_CHECKPOINT_KEYS_BASE = (
        "neuralcomapping",
        "ours_v13:train_s1",
        "ours_v13:train_s2",
        "ours_v13:train_s3",
    )
    OWNED_RL_PER_R_KEYS = ("owned_rl_3r", "owned_rl_5r", "owned_rl_7r", "owned_rl_10r")
    LOO_ABLATION_SPECS = (
        ("去评分器视觉风险分支（w/o Scorer Vision & Hazard, 保留 SPCR, s1）", "loo_no_visual_hazard", False),
        ("端到端隐变量头对照（e2e_latent_heads: sup=off, detach=off, s1）", "loo_no_consequence_sup", True),
        ("有监督无梯度隔离对照（sup_on_detach_off: sup=on, detach=off, s1）", "loo_sup_on_detach_off", True),
        ("去阶段一 PairGridRefiner（w/o Stage-1 PairGrid, 保留阶段二, s1）", "loo_no_pair_grid", True),
        ("去阶段二后果决策层及对应探针（w/o Stage-2 HeadDecisionLayer & Probes, 保留阶段一探针, s1）", "loo_no_head_decision_layer", True),
        ("去中间步逐行 KL 探针监督（w/o Mid-Step Row-KL Probe Sup, s1）", "loo_no_probe_deepsup", True),
    )
    include_extended = bool(getattr(args, "require_extended_tables", False))
    if args.expected_checkpoints_json:
        with open(args.expected_checkpoints_json, "r", encoding="utf-8") as f:
            raw_ckpts = json.load(f)
        if not isinstance(raw_ckpts, dict):
            raise TableValidationError("expected-checkpoints-json must be a JSON object mapping arm/seed keys to 64-hex SHA-256.")
        for k, v in raw_ckpts.items():
            s = str(v or "").strip().lower()
            if not _SHA256_HEX_RE.match(s):
                raise TableValidationError(
                    f"expected-checkpoints-json key {k!r} has invalid 64-hex SHA-256: {v!r}"
                )
            expected_ckpts[str(k)] = s
        missing_ckpt_keys = [k for k in REQUIRED_CHECKPOINT_KEYS_BASE if k not in expected_ckpts]
        # Accept either per-team-size owned_rl_{3,5,7,10}r keys (preferred for native per-R models)
        # or legacy single 'owned_rl' key when a single checkpoint is shared across all R.
        if "owned_rl" not in expected_ckpts:
            missing_ckpt_keys.extend(k for k in OWNED_RL_PER_R_KEYS if k not in expected_ckpts)
        if include_extended:
            for _, abl_slug, _ in LOO_ABLATION_SPECS:
                abl_key = f"{abl_slug}:train_s1"
                if abl_key not in expected_ckpts:
                    missing_ckpt_keys.append(abl_key)
        if strict and missing_ckpt_keys:
            validator.record(
                "protocol_lock",
                "expected_checkpoints_json",
                f"expected-checkpoints-json is missing {len(missing_ckpt_keys)} required learned arm/seed key(s): {missing_ckpt_keys}.",
            )
    elif strict:
        validator.record(
            "protocol_lock",
            "expected_checkpoints_json",
            "strict formal table generation requires --expected-checkpoints-json locking every learned arm/seed "
            f"({list(REQUIRED_CHECKPOINT_KEYS_BASE) + list(OWNED_RL_PER_R_KEYS)}) to its exact 64-hex SHA-256.",
        )

    def _expected_ckpt_for_arm(slug: str, R: int) -> Optional[str]:
        return expected_ckpts.get(f"{slug}_{R}r") or expected_ckpts.get(slug)

    env_seeds = [int(x.strip()) for x in str(args.env_seeds).split(",") if x.strip()]
    if len(env_seeds) != 3:
        raise TableValidationError(
            f"Formal diagonal 3-seed protocol requires exactly 3 env seeds, got {env_seeds}."
        )

    root_dir = str(args.results_root or ROOT)
    all_metrics: Dict[str, object] = {}
    paired_building_stats: Dict[str, Dict[str, Dict[str, float]]] = {}

    BS_SUPER = [("", 1), ("探索性能", 5), ("盲区安全性", 3)]
    BS_HEADERS = [
        "方法", "95%达成率(%) ↑", "90%达成率(%) ↑", "最终覆盖率(%) ↑",
        "覆盖AUC ↑", "总路径(m) ↓", "碰撞停机 ↓", "失效机数 ↓", "时间损失(s) ↓",
    ]
    BS_SPECS = [
        ("r95", 2, True), ("r90", 2, True), ("cov", 1, True), ("auc", 2, True),
        ("path", 1, False), ("cstop", 2, False), ("disab", 3, False), ("tlost", 1, False),
    ]
    STD_SUPER = [("", 1), ("探索性能", 4), ("路径与稳定性", 2)]
    STD_HEADERS = ["方法", "95%达成率(%) ↑", "90%达成率(%) ↑", "最终覆盖率(%) ↑", "覆盖AUC ↑", "总路径(m) ↓", "切换次数 ↓"]
    STD_SPECS = [
        ("r95", 2, True), ("r90", 2, True), ("cov", 1, True), ("auc", 2, True),
        ("path", 1, False), ("sw", 2, False),
    ]

    md_sections = [
        "# C²-Explore 正式冻结评测三线表（Formal Zero-Overlap Protocol）",
        "",
        f"> **锁定提交**：`{expected_git or 'UNLOCKED'}` &emsp;|&emsp; **盲区主测**：205 栋 100% 实时在线 RGB-D（MP3D 69 + HM3D-val 25 + HSSD 111） &emsp;|&emsp; **标准主测**：358 栋（MP3D 90 + HM3D-val 100 + HSSD 168） &emsp;|&emsp; **配对统计**：对角 3-Seed `(train_k, env_k)` + 建筑级 Cluster Bootstrap 95% CI / 双侧 Wilcoxon",
        "",
    ]
    html_sections: List[str] = []
    tex_sections: List[str] = [
        "% 正式冻结协议三线表（Formal v6/v7 Zero-Overlap Protocol）",
        "",
    ]

    def _collect_panel_files(
        subdir: str,
        ds: str,
        arm_slug: str,
        R: int,
        seeds_to_load: Sequence[int],
        scene_dirs: Sequence[str],
        table_name: str,
        arm_disp: str,
    ) -> List[str]:
        fs: List[str] = []
        missing: List[str] = []
        duplicates: List[str] = []
        for es in seeds_to_load:
            for idir in scene_dirs:
                pat = f"{root_dir}/{subdir}/{ds}/{arm_slug}_{R}r/s{es}/{idir}/episode_*.json"
                mm = sorted(glob.glob(pat))
                if not mm:
                    missing.append(f"s{es}/{idir}")
                elif len(mm) > 1:
                    duplicates.append(f"s{es}/{idir}({len(mm)} files)")
                    fs.append(mm[0])
                else:
                    fs.append(mm[0])
        if missing:
            validator.record(
                table_name,
                arm_disp,
                f"missing {len(missing)}/{len(seeds_to_load) * len(scene_dirs)} pre-committed episode(s): {missing[:5]}.",
            )
        if duplicates:
            validator.record(
                table_name,
                arm_disp,
                f"duplicate episode files in {len(duplicates)} slot(s) (expected exactly 1 per slot): {duplicates[:5]}.",
            )
        return fs

    # =========================================================================
    # Table 1 (Formal): 205-Building Online RGB-D Blind-Spot Generalization
    # =========================================================================
    t1_groups = []
    for ds, ds_label in [
        ("mp3d", f"MP3D（{len(blind_spot_scenes['mp3d'])}/90 预固定在线 RGB-D 盲区建筑）"),
        ("hm3dval", f"HM3D-val（{len(blind_spot_scenes['hm3dval'])}/100 预固定在线 RGB-D 盲区建筑）"),
        ("hssd", f"HSSD（{len(blind_spot_scenes['hssd'])}/168 预固定在线 RGB-D 盲区建筑）"),
    ]:
        precommitted_dirs = blind_spot_scenes[ds]
        n_bldg = len(precommitted_dirs)
        for R in (3, 5):
            t_name = f"formal_table1_bs4_{ds}_{R}r"
            single_specs = [
                ("Cost-Utility（原生纯激光）", "costutil", False, False, dict(scorer="costutil", vision_correction="none", risk_memory_mode="none", sensor_source="lidar_only")),
                ("Auction（原生纯激光）", "auction", False, False, dict(scorer="auction", vision_correction="none", risk_memory_mode="none", sensor_source="lidar_only")),
                ("RRT-Assigner（原生纯激光）", "rrt_assigner", False, False, dict(scorer="rrt_assigner", vision_correction="none", risk_memory_mode="none", sensor_source="lidar_only")),
                ("CoExplore-Rank（原生纯激光）", "coexplore_rank", False, False, dict(scorer="coexplore_rank", vision_correction="none", risk_memory_mode="none", sensor_source="lidar_only")),
                ("Hungarian-Rule（原生纯激光）", "hungarian_rule", False, False, dict(scorer="hungarian_rule", vision_correction="none", risk_memory_mode="none", sensor_source="lidar_only")),
                ("NeuralCoMapping（原生纯激光）", "neuralcomapping", True, False, dict(scorer="neuralcomapping", vision_correction="none", risk_memory_mode="none", sensor_source="lidar_only")),
                ("Owned-RL（原生纯激光）", "owned_rl", True, False, dict(scorer="owned_rl", vision_correction="none", risk_memory_mode="none", sensor_source="lidar_only")),
                ("Hungarian-Rule + SegFormer（在线硬掩码）", "hungarian_rule_segformer_hardmask", False, True, dict(scorer="hungarian_rule", vision_correction=("segformer", "segformer_hardmask", "hardmask"), risk_memory_mode=("none", "segformer"), risk_memory_instantiated=False, v13_bayes_intervention=False, v13_causal_lookahead=False, sensor_source="strict_online_rgbd")),
                ("Hungarian-Rule + SPCR（共享安全底座）", "hungarian_rule_spcr", False, True, dict(scorer="hungarian_rule", risk_memory_mode=("learned_soft_v2", "spcr"), sensor_source="strict_online_rgbd", v13_bayes_intervention=True, v13_causal_lookahead=False)),
                ("Hungarian-Rule + SPCR + Lookahead（共享底座）", "hungarian_rule_spcr_lookahead", False, True, dict(scorer="hungarian_rule", risk_memory_mode=("learned_soft_v2", "spcr"), sensor_source="strict_online_rgbd", v13_bayes_intervention=True, v13_causal_lookahead=True)),
            ]
            rows = []
            arm_maps = []
            arm_files: Dict[str, List[str]] = {}
            for disp, slug, req_ckpt, req_online, arm_proto_extra in single_specs:
                fs = _collect_panel_files("ext_bs4", ds, slug, R, env_seeds, precommitted_dirs, t_name, disp)
                arm_files[disp] = fs
                arm_expected_git = (
                    expected_lidar_git
                    if (slug in PURE_LIDAR_BASELINE_SLUGS and not req_online)
                    else expected_git
                )
                arm_proto = {
                    "robots": R,
                    "simulate_comm_delivery": True,
                    "strict_map_delivery": True,
                    "comm_mode": "analytic_default",
                    "comm_fixed_latency_ms": None,
                    "comm_fixed_packet_loss_percent": None,
                    "blind_spot_enabled": True,
                    **arm_proto_extra,
                }
                st, ep_map = validate_and_agg_arm(
                    fs,
                    table=t_name,
                    arm=disp,
                    expected_count=n_bldg * len(env_seeds),
                    validator=validator,
                    allow_legacy=False,
                    expected_git_commit=arm_expected_git,
                    require_checkpoint_sha=req_ckpt,
                    expected_checkpoint_sha256=_expected_ckpt_for_arm(slug, R),
                    require_online_rgbd=req_online,
                    require_blind_spot_metrics=True,
                    expected_protocol=arm_proto,
                )
                rows.append((disp, st, False))
                arm_maps.append((disp, ep_map))

            # Diagonal 3-seed learned arm: (train_s1, env_0), (train_s2, env_1), (train_s3, env_2)
            for disp, slug_base, hl in [
                ("本文方法（Ours, v13-Coupled 3-seed）", "ours_v13", True),
            ]:
                seed_lists = [
                    (
                        f"train_s{k}",
                        _collect_panel_files(
                            "ext_bs4", ds, f"{slug_base}_s{k}", R, [env_seeds[k - 1]], precommitted_dirs,
                            t_name, f"{disp} (train_s{k}, env_s{env_seeds[k - 1]})",
                        ),
                    )
                    for k in (1, 2, 3)
                ]
                ckpt_by_seed = {
                    f"train_s{k}": expected_ckpts[f"{slug_base}:train_s{k}"]
                    for k in (1, 2, 3)
                    if f"{slug_base}:train_s{k}" in expected_ckpts
                } or None
                learned_proto = {
                    "robots": R,
                    "scorer": ("model", "graph", "learned"),
                    "simulate_comm_delivery": True,
                    "strict_map_delivery": True,
                    "comm_mode": "analytic_default",
                    "comm_fixed_latency_ms": None,
                    "comm_fixed_packet_loss_percent": None,
                    "blind_spot_enabled": True,
                    "sensor_source": "strict_online_rgbd",
                    "risk_memory_mode": ("learned_soft_v2", "spcr"),
                    "risk_memory_instantiated": True,
                    "risk_memory_prior_only": False,
                    "risk_memory_interactive_updates_enabled": True,
                    "v13_bayes_intervention": True,
                    "v13_causal_lookahead": True,
                    "v13_node_pose_conf_feat": True,
                    "camera_features_active": True,
                    **_LEARNED_DEBIAS_HYST_PROTO,
                }
                st, u_map = validate_and_agg_seeds(
                    seed_lists,
                    table=t_name,
                    arm=disp,
                    expected_seeds=3,
                    expected_count_per_seed=n_bldg,
                    validator=validator,
                    allow_legacy=False,
                    expected_git_commit=expected_git,
                    require_checkpoint_sha=True,
                    expected_checkpoint_sha256_by_seed=ckpt_by_seed,
                    require_online_rgbd=True,
                    require_blind_spot_metrics=True,
                    pairing_mode="diagonal",
                    expected_protocol=learned_proto,
                    expected_model_git_commit=expected_model_git,
                    checkpoint_provenance=ckpt_provenance,
                )
                rows.append((disp, st, hl))
                arm_maps.append((disp, u_map))
                arm_files[disp] = [p for _, fl in seed_lists for p in fl]

            validate_group_pairing(arm_maps, table=t_name, ref_arm="Hungarian-Rule（原生纯激光）", validator=validator)

            ours_flat = arm_files.get("本文方法（Ours, v13-Coupled 3-seed）") or []
            if ours_flat:
                b_ours = aggregate_per_building(ours_flat, strict_metrics=True, require_blind_spot_metrics=True)
                for ref_name in (
                    "Hungarian-Rule（原生纯激光）",
                    "Hungarian-Rule + SPCR（共享安全底座）",
                    "Hungarian-Rule + SPCR + Lookahead（共享底座）",
                ):
                    rfiles = arm_files.get(ref_name) or []
                    if rfiles:
                        b_ref = aggregate_per_building(rfiles, strict_metrics=True, require_blind_spot_metrics=True)
                        paired_building_stats[f"{t_name}__vs__{ref_name}"] = {
                            mk: paired_building_bootstrap_ci(b_ours, b_ref, mk)
                            for mk in ("r95", "cov", "cstop", "disab", "tlost", "cstop_per_100m")
                        }

            t1_groups.append((f"{ds_label} — {R} 机协同（对角3-Seed，每建筑3环境种子）", rows))
            all_metrics[t_name] = {n: s for n, s, _ in rows}

    m, h, t = build_table(
        "表 1",
        "205 栋零重叠外部测试建筑四类激光盲区 100% 实时在线 RGB-D 主对比（MP3D 69 + HM3D-val 25 + HSSD 111）",
        BS_SUPER, BS_HEADERS, BS_SPECS, t1_groups, "formal_ext_bs4_205",
        "全部视觉对比臂严格启用 --strict-online-rgbd（零磁盘 segcache，frames_rendered > 0）；学习方法按 (train_s1, env_0)/(train_s2, env_1)/(train_s3, env_2) 对角配对并与基线 (env_0, env_1, env_2) 逐回合对齐后按建筑聚合统计。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    # =========================================================================
    # Table 2 (Formal): 358-Building Standard Non-Blindspot Scaling (camera_kept=False)
    # =========================================================================
    STD_COUNTS = [("mp3d", "MP3D（90 栋）", 90), ("hm3dval", "HM3D-val（100 栋）", 100), ("hssd", "HSSD（168 栋）", 168)]
    t2_groups = []
    for ds, ds_label, n_std in STD_COUNTS:
        std_dirs = tuple(f"i{i:04d}" for i in range(n_std))
        for R in (3, 5, 7, 10):
            t_name = f"formal_table2_std_{ds}_{R}r"
            std_single_specs = [
                ("Hungarian-Rule", "hungarian_rule", False),
                ("NeuralCoMapping", "neuralcomapping", True),
                ("Owned-RL", "owned_rl", True),
            ]
            rows = []
            arm_maps = []
            arm_files_t2: Dict[str, List[str]] = {}
            for disp, slug, req_ckpt in std_single_specs:
                fs = _collect_panel_files("ext_std", ds, slug, R, env_seeds, std_dirs, t_name, disp)
                arm_files_t2[disp] = fs
                arm_expected_git = expected_lidar_git if slug in PURE_LIDAR_BASELINE_SLUGS else expected_git
                std_proto = {
                    "robots": R,
                    "scorer": slug,
                    "simulate_comm_delivery": True,
                    "strict_map_delivery": True,
                    "comm_mode": "analytic_default",
                    "comm_fixed_latency_ms": None,
                    "comm_fixed_packet_loss_percent": None,
                    "blind_spot_enabled": False,
                    "sensor_source": "zero_camera",
                }
                st, ep_map = validate_and_agg_arm(
                    fs,
                    table=t_name,
                    arm=disp,
                    expected_count=n_std * len(env_seeds),
                    validator=validator,
                    allow_legacy=False,
                    expected_git_commit=arm_expected_git,
                    require_checkpoint_sha=req_ckpt,
                    expected_checkpoint_sha256=_expected_ckpt_for_arm(slug, R),
                    require_online_rgbd=False,
                    require_blind_spot_metrics=False,
                    expected_protocol=std_proto,
                )
                rows.append((disp, st, False))
                arm_maps.append((disp, ep_map))

            for disp, slug_base, hl in [
                ("本文方法（Ours, camera_kept=False, 3-seed）", "ours_v13", True),
            ]:
                seed_lists = [
                    (
                        f"train_s{k}",
                        _collect_panel_files(
                            "ext_std", ds, f"{slug_base}_s{k}", R, [env_seeds[k - 1]], std_dirs,
                            t_name, f"{disp} (train_s{k}, env_s{env_seeds[k - 1]})",
                        ),
                    )
                    for k in (1, 2, 3)
                ]
                ckpt_by_seed = {
                    f"train_s{k}": expected_ckpts[f"{slug_base}:train_s{k}"]
                    for k in (1, 2, 3)
                    if f"{slug_base}:train_s{k}" in expected_ckpts
                } or None
                std_learned_proto = {
                    "robots": R,
                    "scorer": ("model", "graph", "learned"),
                    "simulate_comm_delivery": True,
                    "strict_map_delivery": True,
                    "comm_mode": "analytic_default",
                    "comm_fixed_latency_ms": None,
                    "comm_fixed_packet_loss_percent": None,
                    "blind_spot_enabled": False,
                    "sensor_source": "zero_camera",
                    "camera_features_active": False,
                    **_LEARNED_DEBIAS_HYST_PROTO,
                }
                st, u_map = validate_and_agg_seeds(
                    seed_lists,
                    table=t_name,
                    arm=disp,
                    expected_seeds=3,
                    expected_count_per_seed=n_std,
                    validator=validator,
                    allow_legacy=False,
                    expected_git_commit=expected_cpu_eval_git,
                    require_checkpoint_sha=True,
                    expected_checkpoint_sha256_by_seed=ckpt_by_seed,
                    require_online_rgbd=False,
                    require_blind_spot_metrics=False,
                    pairing_mode="diagonal",
                    expected_protocol=std_learned_proto,
                    expected_model_git_commit=expected_model_git,
                    checkpoint_provenance=ckpt_provenance,
                )
                rows.append((disp, st, hl))
                arm_maps.append((disp, u_map))
                arm_files_t2[disp] = [p for _, fl in seed_lists for p in fl]
            validate_group_pairing(arm_maps, table=t_name, ref_arm="Hungarian-Rule", validator=validator)
            ours_t2 = arm_files_t2.get("本文方法（Ours, camera_kept=False, 3-seed）") or []
            if ours_t2:
                b_ours_t2 = aggregate_per_building(ours_t2, strict_metrics=True, require_blind_spot_metrics=False)
                for ref_name in ("Hungarian-Rule",):
                    rf = arm_files_t2.get(ref_name) or []
                    if rf:
                        b_ref_t2 = aggregate_per_building(rf, strict_metrics=True, require_blind_spot_metrics=False)
                        paired_building_stats[f"{t_name}__vs__{ref_name}"] = {
                            mk: paired_building_bootstrap_ci(b_ours_t2, b_ref_t2, mk)
                            for mk in ("r95", "cov", "auc", "path")
                        }
            t2_groups.append((f"{ds_label} — {R} 机", rows))
            all_metrics[t_name] = {n: s for n, s, _ in rows}

    m, h, t = build_table(
        "表 2",
        "358 栋零重叠外部建筑无盲区标准探索与团队规模扩展（camera_kept=False；Ours 10R 为零样本外推，Owned-RL 为原生 10R 权重）",
        STD_SUPER, STD_HEADERS, STD_SPECS, t2_groups, "formal_ext_std_358",
        "标准探索协议关闭视觉分支（camera_kept=False）。Ours 训练仅见 R≤8，10R 属于零样本编队规模外推；Owned-RL 按 3/5/7/10R 加载原生队规模权重并独立锁定 SHA-256。对角 3-seed 配对提供建筑级配对比较（不分离训练种子方差与环境种子方差）。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    # =========================================================================
    # Extended Formal Tables 3, 4, 5, 6, 7 (enabled via --require-extended-tables)
    # =========================================================================
    if include_extended:
        # Table 3 (Formal): 205-Building Online RGB-D Comm Stress (3R, 3 regimes incl. 2000ms+80% OOD)
        COMM_REGIMES = [
            ("delay500_drop30", 500.0, 30.0, "中度弱网（500 ms + 30% 丢包，分布内）"),
            ("delay1000_drop50", 1000.0, 50.0, "重度弱网（1000 ms + 50% 丢包，分布内）"),
            ("delay2000_drop80", 2000.0, 80.0, "极端弱网（2000 ms + 80% 丢包，Zero-Shot OOD）"),
        ]
        t3_groups = []
        for reg_slug, reg_lat_ms, reg_loss_pct, reg_label in COMM_REGIMES:
            for ds, ds_label in [
                ("mp3d", f"MP3D（{len(blind_spot_scenes['mp3d'])} 栋）"),
                ("hm3dval", f"HM3D-val（{len(blind_spot_scenes['hm3dval'])} 栋）"),
                ("hssd", f"HSSD（{len(blind_spot_scenes['hssd'])} 栋）"),
            ]:
                precommitted_dirs = blind_spot_scenes[ds]
                n_bldg = len(precommitted_dirs)
                t_name = f"formal_table3_comm_{reg_slug}_{ds}_3r"
                rows = []
                arm_maps = []
                arm_files_t3: Dict[str, List[str]] = {}
                comm_base_proto = {
                    "robots": 3,
                    "simulate_comm_delivery": True,
                    "strict_map_delivery": True,
                    "comm_mode": "fixed_override",
                    "comm_fixed_latency_ms": reg_lat_ms,
                    "comm_fixed_packet_loss_percent": reg_loss_pct,
                    "blind_spot_enabled": True,
                }
                for disp, slug, req_online, extra_p in [
                    ("Hungarian-Rule（原生纯激光）", "hungarian_rule", False, dict(scorer="hungarian_rule", sensor_source="lidar_only", vision_correction="none", risk_memory_mode="none")),
                    ("Hungarian-Rule + SPCR（共享安全底座）", "hungarian_rule_spcr", True, dict(scorer="hungarian_rule", sensor_source="strict_online_rgbd", risk_memory_mode=("learned_soft_v2", "spcr"), v13_bayes_intervention=True, v13_causal_lookahead=True)),
                ]:
                    fs = _collect_panel_files(f"ext_comm/{reg_slug}", ds, slug, 3, env_seeds, precommitted_dirs, t_name, disp)
                    arm_files_t3[disp] = fs
                    arm_git = expected_git if req_online else expected_cpu_eval_git
                    st, ep_map = validate_and_agg_arm(
                        fs, table=t_name, arm=disp, expected_count=n_bldg * len(env_seeds),
                        validator=validator, allow_legacy=False, expected_git_commit=arm_git,
                        require_checkpoint_sha=False, require_online_rgbd=req_online, require_blind_spot_metrics=True,
                        expected_protocol={**comm_base_proto, **extra_p},
                    )
                    rows.append((disp, st, False)); arm_maps.append((disp, ep_map))
                for disp, slug_base, ckpt_base, pose_conf_on, hl in [
                    ("Ours w/o PoseConf（关位姿置信度3-seed）", "ours_v13_noposeconf", "ours_v13", False, False),
                    ("本文方法（Ours, v13-Coupled 3-seed）", "ours_v13", "ours_v13", True, True),
                ]:
                    seed_lists = [
                        (f"train_s{k}", _collect_panel_files(
                            f"ext_comm/{reg_slug}", ds, f"{slug_base}_s{k}", 3, [env_seeds[k - 1]],
                            precommitted_dirs, t_name, f"{disp} (train_s{k}, env_s{env_seeds[k - 1]})",
                        ))
                        for k in (1, 2, 3)
                    ]
                    ckpt_by_seed = {
                        f"train_s{k}": expected_ckpts[f"{ckpt_base}:train_s{k}"]
                        for k in (1, 2, 3) if f"{ckpt_base}:train_s{k}" in expected_ckpts
                    } or None
                    st, u_map = validate_and_agg_seeds(
                        seed_lists, table=t_name, arm=disp, expected_seeds=3, expected_count_per_seed=n_bldg,
                        validator=validator, allow_legacy=False, expected_git_commit=expected_git,
                        require_checkpoint_sha=True, expected_checkpoint_sha256_by_seed=ckpt_by_seed,
                        require_online_rgbd=True, require_blind_spot_metrics=True, pairing_mode="diagonal",
                        expected_model_git_commit=expected_model_git,
                        checkpoint_provenance=ckpt_provenance,
                        expected_protocol={
                            **comm_base_proto,
                            "scorer": ("model", "graph", "learned"),
                            "sensor_source": "strict_online_rgbd",
                            "risk_memory_mode": ("learned_soft_v2", "spcr"),
                            "v13_bayes_intervention": True,
                            "v13_causal_lookahead": True,
                            "v13_node_pose_conf_feat": pose_conf_on,
                            "camera_features_active": True,
                            **_LEARNED_DEBIAS_HYST_PROTO,
                        },
                    )
                    rows.append((disp, st, hl)); arm_maps.append((disp, u_map))
                    arm_files_t3[disp] = [p for _, fl in seed_lists for p in fl]
                validate_group_pairing(arm_maps, table=t_name, ref_arm="Hungarian-Rule（原生纯激光）", validator=validator)
                ours_t3 = arm_files_t3.get("本文方法（Ours, v13-Coupled 3-seed）") or []
                if ours_t3:
                    b_ours_t3 = aggregate_per_building(ours_t3, strict_metrics=True, require_blind_spot_metrics=True)
                    for ref_name in (
                        "Hungarian-Rule + SPCR（共享安全底座）",
                        "Ours w/o PoseConf（关位姿置信度3-seed）",
                    ):
                        rf = arm_files_t3.get(ref_name) or []
                        if rf:
                            b_ref_t3 = aggregate_per_building(rf, strict_metrics=True, require_blind_spot_metrics=True)
                            paired_building_stats[f"{t_name}__vs__{ref_name}"] = {
                                mk: paired_building_bootstrap_ci(b_ours_t3, b_ref_t3, mk)
                                for mk in ("r95", "cov", "cstop", "disab", "tlost", "cstop_per_100m")
                            }
                t3_groups.append((f"{reg_label} — {ds_label}（3 机）", rows))
                all_metrics[t_name] = {n: s for n, s, _ in rows}
        m, h, t = build_table(
            "表 3",
            "205 栋盲区建筑异步通信受限压力测试（3 机，100% 实时在线 RGB-D，含 2000ms+80% OOD 极端弱网）",
            BS_SUPER, BS_HEADERS, BS_SPECS, t3_groups, "formal_ext_comm_205",
            "视觉对比臂全部在同机双卡 RTX PRO 6000 上以 --strict-online-rgbd 运行并逐回合校验 comm_fixed_latency_ms / comm_fixed_packet_loss_percent / strict_map_delivery / PoseConf 生效开关；500ms/30% 与 1000ms/50% 为训练分布内弱网，2000ms/80% 为训练未见极端弱网外推。",
            strict=False,
        )
        md_sections.append(m); html_sections.append(h); tex_sections.append(t)

        # Table 4 (Formal): Architecture & Training Ablations (1-train s1 x 3-env + train_s1 control)
        ABL_HEADERS = ["消融变体"] + BS_HEADERS[1:]
        t4_groups = []
        for ds, ds_label in [
            ("mp3d", f"MP3D（{len(blind_spot_scenes['mp3d'])} 栋）"),
            ("hm3dval", f"HM3D-val（{len(blind_spot_scenes['hm3dval'])} 栋）"),
            ("hssd", f"HSSD（{len(blind_spot_scenes['hssd'])} 栋）"),
        ]:
            precommitted_dirs = blind_spot_scenes[ds]
            n_bldg = len(precommitted_dirs)
            for R in (3, 5):
                t_name = f"formal_table4_loo_{ds}_{R}r"
                rows = []
                arm_maps = []
                arm_files_t4: Dict[str, List[str]] = {}
                t4_base_proto = {
                    "robots": R,
                    "scorer": ("model", "graph", "learned"),
                    "simulate_comm_delivery": True,
                    "strict_map_delivery": True,
                    "comm_mode": "analytic_default",
                    "comm_fixed_latency_ms": None,
                    "comm_fixed_packet_loss_percent": None,
                    "blind_spot_enabled": True,
                    "sensor_source": "strict_online_rgbd",
                    "risk_memory_mode": ("learned_soft_v2", "spcr"),
                    "risk_memory_instantiated": True,
                    "risk_memory_prior_only": False,
                    "risk_memory_interactive_updates_enabled": True,
                    "v13_bayes_intervention": True,
                    "v13_causal_lookahead": True,
                    "v13_node_pose_conf_feat": True,
                    **_LEARNED_DEBIAS_HYST_PROTO,
                }
                for disp, abl_slug, _ in LOO_ABLATION_SPECS:
                    fs = _collect_panel_files("ext_bs4", ds, f"{abl_slug}_s1", R, env_seeds, precommitted_dirs, t_name, disp)
                    arm_files_t4[disp] = fs
                    st, ep_map = validate_and_agg_arm(
                        fs, table=t_name, arm=disp, expected_count=n_bldg * len(env_seeds),
                        validator=validator, allow_legacy=False, expected_git_commit=expected_git,
                        require_checkpoint_sha=True, expected_checkpoint_sha256=expected_ckpts.get(f"{abl_slug}:train_s1"),
                        require_online_rgbd=True, require_blind_spot_metrics=True,
                        expected_protocol=t4_base_proto,
                        expected_model_git_commit=expected_model_git,
                        checkpoint_provenance=ckpt_provenance,
                    )
                    rows.append((disp, st, False)); arm_maps.append((disp, ep_map))
                s1_disp = "本文完整方法（Ours, train_s1 控制种子对照）"
                s1_fs = _collect_panel_files("ext_bs4", ds, "ours_v13_s1", R, env_seeds, precommitted_dirs, t_name, s1_disp)
                arm_files_t4[s1_disp] = s1_fs
                s1_st, s1_map = validate_and_agg_arm(
                    s1_fs, table=t_name, arm=s1_disp, expected_count=n_bldg * len(env_seeds),
                    validator=validator, allow_legacy=False, expected_git_commit=expected_git,
                    require_checkpoint_sha=True, expected_checkpoint_sha256=expected_ckpts.get("ours_v13:train_s1"),
                    require_online_rgbd=True, require_blind_spot_metrics=True,
                    expected_protocol=t4_base_proto,
                    expected_model_git_commit=expected_model_git,
                    checkpoint_provenance=ckpt_provenance,
                )
                rows.append((s1_disp, s1_st, True)); arm_maps.append((s1_disp, s1_map))
                validate_group_pairing(arm_maps, table=t_name, ref_arm=s1_disp, validator=validator)
                if s1_fs:
                    b_s1 = aggregate_per_building(s1_fs, strict_metrics=True, require_blind_spot_metrics=True)
                    for disp, _, _ in LOO_ABLATION_SPECS:
                        af = arm_files_t4.get(disp) or []
                        if af:
                            b_abl = aggregate_per_building(af, strict_metrics=True, require_blind_spot_metrics=True)
                            paired_building_stats[f"{t_name}__s1_vs__{disp}"] = {
                                mk: paired_building_bootstrap_ci(b_s1, b_abl, mk)
                                for mk in ("r95", "cov", "cstop", "disab", "tlost", "cstop_per_100m")
                            }
                # Direct conditional supervision comparison with detach=off held constant:
                # sup_on_detach_off (sup=on, detach=off) vs e2e_latent_heads (sup=off, detach=off)
                sup_disp = "有监督无梯度隔离对照（sup_on_detach_off: sup=on, detach=off, s1）"
                e2e_disp = "端到端隐变量头对照（e2e_latent_heads: sup=off, detach=off, s1）"
                sup_fs = arm_files_t4.get(sup_disp) or []
                e2e_fs = arm_files_t4.get(e2e_disp) or []
                if sup_fs and e2e_fs:
                    b_sup = aggregate_per_building(sup_fs, strict_metrics=True, require_blind_spot_metrics=True)
                    b_e2e = aggregate_per_building(e2e_fs, strict_metrics=True, require_blind_spot_metrics=True)
                    paired_building_stats[f"{t_name}__sup_on_detach_off_vs__e2e_latent_heads"] = {
                        mk: paired_building_bootstrap_ci(b_sup, b_e2e, mk)
                        for mk in ("r95", "cov", "cstop", "disab", "tlost", "cstop_per_100m")
                    }
                t4_groups.append((f"{ds_label} — {R} 机（固定训练种子 train_s1 × 3 环境种子）", rows))
                all_metrics[t_name] = {n: s for n, s, _ in rows}
        m, h, t = build_table(
            "表 4",
            "205 栋盲区建筑核心架构与训练机制消融（1-train s1 × 3-env，100% 在线 RGB-D）",
            BS_SUPER, ABL_HEADERS, BS_SPECS, t4_groups, "formal_ext_loo_205",
            "各变体均采用完全一致的 75:25 语料与 15 epoch AdamW+Cosine 配方从随机初始化训练；三点对照支持两项条件效应检验：(1) sup_on_detach_off vs e2e_latent_heads（在 detach=off 条件下检验物理后果监督效应）；(2) Full Ours vs sup_on_detach_off（在监督开启条件下检验梯度隔离 detach 效应），不宣称完整 2×2 全因子因果证明；1-train × 3-env 控制训练随机种子一致以检验该次训练模型的环境泛化，不等价于 3 次独立训练重复。",
            strict=False,
        )
        md_sections.append(m); html_sections.append(h); tex_sections.append(t)

        # Table 5 (Formal): Inference-time SPCR + Causal Lookahead Staircase Ablation (3-seed diagonal + Rule control)
        t5_groups = []
        for ds, ds_label in [
            ("mp3d", f"MP3D（{len(blind_spot_scenes['mp3d'])} 栋）"),
            ("hm3dval", f"HM3D-val（{len(blind_spot_scenes['hm3dval'])} 栋）"),
            ("hssd", f"HSSD（{len(blind_spot_scenes['hssd'])} 栋）"),
        ]:
            precommitted_dirs = blind_spot_scenes[ds]
            n_bldg = len(precommitted_dirs)
            for R in (3, 5):
                t_name = f"formal_table5_spcr_{ds}_{R}r"
                rows = []
                arm_maps = []
                arm_files_t5: Dict[str, List[str]] = {}
                t5_comm = {
                    "robots": R,
                    "simulate_comm_delivery": True,
                    "strict_map_delivery": True,
                    "comm_mode": "analytic_default",
                    "comm_fixed_latency_ms": None,
                    "comm_fixed_packet_loss_percent": None,
                    "blind_spot_enabled": True,
                }
                for disp, slug_base, req_online, extra_p, hl in [
                    ("仅激光无视觉记忆（Ours, vc=none）", "ours_v13_vcnone", False, dict(scorer=("model", "graph", "learned"), sensor_source="lidar_only", vision_correction="none", risk_memory_mode="none", risk_memory_instantiated=False, v13_bayes_intervention=False, v13_causal_lookahead=False), False),
                    ("在线硬掩码避障（Ours + Hard SegFormer Mask）", "ours_v13_hardmask", True, dict(scorer=("model", "graph", "learned"), sensor_source="strict_online_rgbd", vision_correction=("segformer", "segformer_hardmask", "hardmask"), risk_memory_mode=("none", "segformer"), risk_memory_instantiated=False, v13_bayes_intervention=False, v13_causal_lookahead=False), False),
                    ("SPCR 先验分级松弛（Ours + SPCR Prior-Only）", "ours_v13_prior_only", True, dict(scorer=("model", "graph", "learned"), sensor_source="strict_online_rgbd", risk_memory_mode="prior_only", risk_memory_instantiated=True, risk_memory_prior_only=True, risk_memory_interactive_updates_enabled=False, v13_bayes_intervention=False, v13_causal_lookahead=False), False),
                    ("交互式安全记忆无前瞻（Ours + SPCR, w/o Lookahead）", "ours_v13_spcr_nola", True, dict(scorer=("model", "graph", "learned"), sensor_source="strict_online_rgbd", risk_memory_mode=("learned_soft_v2", "spcr"), risk_memory_instantiated=True, risk_memory_prior_only=False, risk_memory_interactive_updates_enabled=True, v13_bayes_intervention=True, v13_causal_lookahead=False), False),
                    ("完整系统（Ours + SPCR + Causal Lookahead）", "ours_v13", True, dict(scorer=("model", "graph", "learned"), sensor_source="strict_online_rgbd", risk_memory_mode=("learned_soft_v2", "spcr"), risk_memory_instantiated=True, risk_memory_prior_only=False, risk_memory_interactive_updates_enabled=True, v13_bayes_intervention=True, v13_causal_lookahead=True), True),
                ]:
                    seed_lists = [
                        (f"train_s{k}", _collect_panel_files(
                            "ext_bs4", ds, f"{slug_base}_s{k}", R, [env_seeds[k - 1]],
                            precommitted_dirs, t_name, f"{disp} (train_s{k}, env_s{env_seeds[k - 1]})",
                        ))
                        for k in (1, 2, 3)
                    ]
                    ckpt_by_seed = {
                        f"train_s{k}": expected_ckpts[f"ours_v13:train_s{k}"]
                        for k in (1, 2, 3) if f"ours_v13:train_s{k}" in expected_ckpts
                    } or None
                    st, u_map = validate_and_agg_seeds(
                        seed_lists, table=t_name, arm=disp, expected_seeds=3, expected_count_per_seed=n_bldg,
                        validator=validator, allow_legacy=False, expected_git_commit=(expected_git if req_online else expected_cpu_eval_git),
                        require_checkpoint_sha=True, expected_checkpoint_sha256_by_seed=ckpt_by_seed,
                        require_online_rgbd=req_online, require_blind_spot_metrics=True, pairing_mode="diagonal",
                        expected_model_git_commit=expected_model_git,
                        checkpoint_provenance=ckpt_provenance,
                        expected_protocol={**t5_comm, **extra_p, **_LEARNED_DEBIAS_HYST_PROTO},
                    )
                    rows.append((disp, st, hl)); arm_maps.append((disp, u_map))
                    arm_files_t5[disp] = [p for _, fl in seed_lists for p in fl]
                # Shared-base Rule + SPCR + Lookahead control in Table 5
                rule_t5_disp = "规则分配 + SPCR + Lookahead（同安全底座对照）"
                rule_t5_fs = _collect_panel_files("ext_bs4", ds, "hungarian_rule_spcr_lookahead", R, env_seeds, precommitted_dirs, t_name, rule_t5_disp)
                arm_files_t5[rule_t5_disp] = rule_t5_fs
                rule_t5_st, rule_t5_map = validate_and_agg_arm(
                    rule_t5_fs, table=t_name, arm=rule_t5_disp, expected_count=n_bldg * len(env_seeds),
                    validator=validator, allow_legacy=False, expected_git_commit=expected_git,
                    require_checkpoint_sha=False, require_online_rgbd=True, require_blind_spot_metrics=True,
                    expected_protocol={**t5_comm, "scorer": "hungarian_rule", "sensor_source": "strict_online_rgbd", "risk_memory_mode": ("learned_soft_v2", "spcr"), "v13_bayes_intervention": True, "v13_causal_lookahead": True},
                )
                rows.append((rule_t5_disp, rule_t5_st, False)); arm_maps.append((rule_t5_disp, rule_t5_map))
                validate_group_pairing(arm_maps, table=t_name, ref_arm="仅激光无视觉记忆（Ours, vc=none）", validator=validator)
                ours_t5 = arm_files_t5.get("完整系统（Ours + SPCR + Causal Lookahead）") or []
                if ours_t5:
                    b_ours_t5 = aggregate_per_building(ours_t5, strict_metrics=True, require_blind_spot_metrics=True)
                    for ref_name in (
                        "仅激光无视觉记忆（Ours, vc=none）",
                        "交互式安全记忆无前瞻（Ours + SPCR, w/o Lookahead）",
                        rule_t5_disp,
                    ):
                        rf = arm_files_t5.get(ref_name) or []
                        if rf:
                            b_ref_t5 = aggregate_per_building(rf, strict_metrics=True, require_blind_spot_metrics=True)
                            paired_building_stats[f"{t_name}__vs__{ref_name}"] = {
                                mk: paired_building_bootstrap_ci(b_ours_t5, b_ref_t5, mk)
                                for mk in ("r95", "cov", "cstop", "disab", "tlost", "cstop_per_100m")
                            }
                t5_groups.append((f"{ds_label} — {R} 机（固定同一套 Ours 3-seed 权重 + 同底座 Rule）", rows))
                all_metrics[t_name] = {n: s for n, s, _ in rows}
        m, h, t = build_table(
            "表 5",
            "205 栋盲区建筑推理期安全记忆（SPCR）与因果前瞻（Lookahead）阶梯消融（100% 在线 RGB-D）",
            BS_SUPER, ABL_HEADERS, BS_SPECS, t5_groups, "formal_ext_spcr_205",
            "固定同一套 Ours v13-Coupled 3-seed 权重，逐回合校验 vision_correction / risk_memory_mode / v13_bayes_intervention / v13_causal_lookahead 生效开关，拆解视觉硬掩码、分级松弛、双向贝叶斯更新与因果前瞻的净增量，并对照同底座 Rule + SPCR + Lookahead。",
            strict=False,
        )
        md_sections.append(m); html_sections.append(h); tex_sections.append(t)

        # Table 6 (Formal): Offline Consequence & Debiased Hazard Calibration Audit + Rendering
        t6_path = getattr(args, "table6_calibration_json", None)
        if not t6_path or not os.path.isfile(t6_path):
            validator.record(
                "formal_table6_calibration",
                "table6_calibration_json",
                "extended formal table generation requires --table6-calibration-json with 4 physical consequence heads + 4 debiased HazardHead channels (AUPRC/AUROC/ECE/Brier) + provenance.",
            )
        else:
            with open(t6_path, "r", encoding="utf-8") as f:
                t6_data = json.load(f)
            if not isinstance(t6_data, dict):
                validator.record("formal_table6_calibration", "schema", "table6 calibration JSON must be a JSON object.")
                t6_data = {}
            # Provenance lock on Table 6: bind arm_key -> expected_checkpoints_json SHA + pre-registered split + protocol fingerprint
            t6_arm_key = str(t6_data.get("arm_key") or "").strip()
            t6_ckpt = str(t6_data.get("model_checkpoint_sha256") or "").strip().lower()
            if not t6_arm_key or t6_arm_key not in expected_ckpts:
                validator.record(
                    "formal_table6_calibration",
                    "provenance",
                    f"table6 calibration JSON arm_key={t6_arm_key!r} is missing or not registered in --expected-checkpoints-json.",
                )
            if not _SHA256_HEX_RE.match(t6_ckpt):
                validator.record("formal_table6_calibration", "provenance", f"invalid/missing 64-hex model_checkpoint_sha256: {t6_ckpt!r}.")
            elif t6_arm_key in expected_ckpts and t6_ckpt != expected_ckpts[t6_arm_key]:
                validator.record(
                    "formal_table6_calibration",
                    "provenance",
                    f"table6 model_checkpoint_sha256={t6_ckpt!r} does not match expected_checkpoints_json[{t6_arm_key!r}]={expected_ckpts[t6_arm_key]!r}.",
                )
            if expected_model_git:
                t6_mgit = str(t6_data.get("model_training_git_commit") or "").strip().lower() or None
                if not t6_mgit and t6_ckpt in ckpt_provenance:
                    t6_mgit = str(ckpt_provenance[t6_ckpt].get("training_git_commit") or ckpt_provenance[t6_ckpt].get("git_commit") or "").strip().lower() or None
                if not t6_mgit or not _GIT_SHA_FULL_RE.match(t6_mgit) or not t6_mgit.startswith(expected_model_git):
                    validator.record(
                        "formal_table6_calibration",
                        "provenance",
                        f"table6 model_training_git_commit={t6_mgit!r} does not match --expected-model-git-commit={expected_model_git!r}.",
                    )
            ALLOWED_T6_SPLITS = frozenset({"fixed_val24", "external_205_blindspot_snapshot"})
            t6_split = str(t6_data.get("dataset_split") or "").strip()
            if t6_split not in ALLOWED_T6_SPLITS:
                validator.record(
                    "formal_table6_calibration",
                    "provenance",
                    f"table6 dataset_split={t6_split!r} is not in pre-registered splits {sorted(ALLOWED_T6_SPLITS)}.",
                )
            t6_split_sha = str(t6_data.get("dataset_split_sha256") or "").strip().lower()
            if not _SHA256_HEX_RE.match(t6_split_sha):
                validator.record("formal_table6_calibration", "provenance", f"invalid/missing 64-hex dataset_split_sha256: {t6_split_sha!r}.")
            t6_proto_fp = str(t6_data.get("eval_protocol_fingerprint") or "").strip()
            exp_t6_fp = str(getattr(args, "expected_table6_protocol_fingerprint", None) or "").strip()
            if not t6_proto_fp:
                validator.record("formal_table6_calibration", "provenance", "missing non-empty eval_protocol_fingerprint in table6 calibration JSON.")
            elif exp_t6_fp:
                if t6_proto_fp != exp_t6_fp:
                    validator.record(
                        "formal_table6_calibration",
                        "provenance",
                        f"table6 eval_protocol_fingerprint={t6_proto_fp!r} does not match --expected-table6-protocol-fingerprint={exp_t6_fp!r}.",
                    )
            elif strict:
                validator.record(
                    "formal_table6_calibration",
                    "provenance",
                    "strict extended table generation requires --expected-table6-protocol-fingerprint to lock Table 6 eval_protocol_fingerprint.",
                )
            # 1) 4 physical consequence heads
            req_heads = ("opportunity", "travel_cost", "comm_risk", "physical_switch")
            ch_heads = t6_data.get("consequence_heads")
            if not isinstance(ch_heads, dict):
                validator.record("formal_table6_calibration", "consequence_heads", "missing 'consequence_heads' object covering all 4 physical heads.")
                ch_heads = {}
            t6a_md = [
                "### 表 6a：四类物理后果头离线预测精度与有效监督覆盖率",
                "",
                "| 物理后果头 | RMSE | Rank Acc | 有效监督对数 | 对级覆盖率 |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
            t6a_tex = [
                "\\begin{table}[t]\\centering\\caption{Offline Physical Consequence Head Accuracy and Pairwise Coverage}",
                "\\begin{tabular}{lcccc}\\toprule",
                "Head & RMSE & Rank Acc & Valid Pairs & Coverage \\\\\\midrule",
            ]
            for hname in req_heads:
                hd = ch_heads.get(hname)
                if not isinstance(hd, dict):
                    validator.record("formal_table6_calibration", f"consequence_head:{hname}", f"missing consequence head entry {hname!r}.")
                    continue
                rmse_v = hd.get("rmse")
                rank_v = hd.get("rank_acc")
                n_pairs = hd.get("n_valid_pairs")
                cov_v = hd.get("pair_coverage")
                if not (_is_finite_number(rmse_v) and float(rmse_v) >= 0.0):
                    validator.record("formal_table6_calibration", f"consequence_head:{hname}", f"invalid rmse={rmse_v!r}.")
                if hd.get("rank_acc_status") == "not_applicable":
                    rank_str = "N/A"
                elif _is_finite_number(rank_v) and 0.0 <= float(rank_v) <= 1.0:
                    rank_str = f"{float(rank_v):.4f}"
                else:
                    validator.record("formal_table6_calibration", f"consequence_head:{hname}", f"invalid rank_acc={rank_v!r} (must be in [0,1] or rank_acc_status='not_applicable').")
                    rank_str = "ERR"
                if isinstance(n_pairs, bool) or not isinstance(n_pairs, int) or n_pairs <= 0:
                    validator.record("formal_table6_calibration", f"consequence_head:{hname}", f"invalid n_valid_pairs={n_pairs!r}.")
                if not (_is_finite_number(cov_v) and 0.0 <= float(cov_v) <= 1.0):
                    validator.record("formal_table6_calibration", f"consequence_head:{hname}", f"invalid pair_coverage={cov_v!r}.")
                rmse_s = f"{float(rmse_v):.4f}" if _is_finite_number(rmse_v) else "ERR"
                cov_s = f"{float(cov_v)*100.0:.1f}\\%" if _is_finite_number(cov_v) else "ERR"
                cov_md = f"{float(cov_v)*100.0:.1f}%" if _is_finite_number(cov_v) else "ERR"
                h_tex = hname.replace("_", "\\_")
                t6a_md.append(f"| `{hname}` | {rmse_s} | {rank_str} | {n_pairs} | {cov_md} |")
                t6a_tex.append(f"{h_tex} & {rmse_s} & {rank_str} & {n_pairs} & {cov_s} \\\\")
            t6a_tex.extend(["\\bottomrule\\end{tabular}\\end{table}", ""])
            # 2) 4 HazardHead channels with strict numeric finiteness & explicit single-class N/A guard
            req_ch = ("line_contact", "disk_contact", "line_glass", "unreachable")
            hz_ch = t6_data.get("hazard_channels")
            if not isinstance(hz_ch, dict):
                validator.record("formal_table6_calibration", "hazard_channels", "missing 'hazard_channels' object.")
                hz_ch = {}
            t6b_md = [
                "",
                "### 表 6b：视觉风险头（HazardHead）四通道去偏概率离线判别与校准评估",
                "",
                "| 风险通道 | AUPRC ↑ | AUROC ↑ | ECE ↓ | Brier ↓ | 状态 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
            t6b_tex = [
                "\\begin{table}[t]\\centering\\caption{Offline Debiased HazardHead Discrimination and Calibration}",
                "\\begin{tabular}{lccccc}\\toprule",
                "Channel & AUPRC $\\uparrow$ & AUROC $\\uparrow$ & ECE $\\downarrow$ & Brier $\\downarrow$ & Status \\\\\\midrule",
            ]
            for ch in req_ch:
                cd = hz_ch.get(ch)
                if not isinstance(cd, dict):
                    validator.record("formal_table6_calibration", f"hazard_channel:{ch}", f"missing hazard channel entry {ch!r}.")
                    continue
                status = str(cd.get("status") or "computed").strip()
                ece_v, brier_v = cd.get("ece"), cd.get("brier")
                for mname, mv in (("ece", ece_v), ("brier", brier_v)):
                    if not (_is_finite_number(mv) and 0.0 <= float(mv) <= 1.0):
                        validator.record("formal_table6_calibration", f"hazard_channel:{ch}", f"invalid {mname}={mv!r} (must be finite float in [0,1]).")
                auprc_v, auroc_v = cd.get("auprc"), cd.get("auroc")
                if status == "not_applicable_single_class":
                    npos, nneg = cd.get("n_pos"), cd.get("n_neg")
                    valid_counts = (
                        isinstance(npos, int) and not isinstance(npos, bool) and npos >= 0
                        and isinstance(nneg, int) and not isinstance(nneg, bool) and nneg >= 0
                        and (npos + nneg) > 0
                        and ((npos == 0) != (nneg == 0))
                    )
                    if not valid_counts:
                        validator.record(
                            "formal_table6_calibration",
                            f"hazard_channel:{ch}",
                            f"status='not_applicable_single_class' requires non-negative ints n_pos={npos!r}, n_neg={nneg!r} with total>0 and exactly one equal to 0.",
                        )
                    auprc_s, auroc_s = "N/A (single-class)", "N/A (single-class)"
                else:
                    for mname, mv in (("auprc", auprc_v), ("auroc", auroc_v)):
                        if not (_is_finite_number(mv) and 0.0 <= float(mv) <= 1.0):
                            validator.record("formal_table6_calibration", f"hazard_channel:{ch}", f"invalid {mname}={mv!r} (must be finite float in [0,1]; null is forbidden unless status='not_applicable_single_class').")
                    auprc_s = f"{float(auprc_v):.4f}" if _is_finite_number(auprc_v) else "ERR"
                    auroc_s = f"{float(auroc_v):.4f}" if _is_finite_number(auroc_v) else "ERR"
                ece_s = f"{float(ece_v):.4f}" if _is_finite_number(ece_v) else "ERR"
                brier_s = f"{float(brier_v):.4f}" if _is_finite_number(brier_v) else "ERR"
                ch_tex = ch.replace("_", "\\_")
                st_tex = status.replace("_", "\\_")
                t6b_md.append(f"| `{ch}` | {auprc_s} | {auroc_s} | {ece_s} | {brier_s} | {status} |")
                t6b_tex.append(f"{ch_tex} & {auprc_s} & {auroc_s} & {ece_s} & {brier_s} & {st_tex} \\\\")
            t6b_tex.extend(["\\bottomrule\\end{tabular}\\end{table}", ""])
            md_sections.extend(t6a_md + t6b_md + [""])
            tex_sections.extend(t6a_tex + t6b_tex)
            all_metrics["formal_table6_calibration"] = t6_data

        # Table 7 (Formal): Cross-Domain Static-Map Transfer (Radish 3 maps + TartanAir Factory 1 map)
        CROSS_DOMAINS = [("radish", "Radish/AIS-Freiburg（3 场真实 2D SLAM 静态图）", 3), ("tartanair", "TartanAir Factory（1 场合成 3D 切片图）", 1)]
        t7_groups = []
        for ds, ds_label, n_maps in CROSS_DOMAINS:
            map_dirs = tuple(f"i{i:04d}" for i in range(n_maps))
            for R in (3, 5):
                t_name = f"formal_table7_xdom_{ds}_{R}r"
                rows = []
                arm_maps = []
                for disp, slug, req_ckpt in [
                    ("Hungarian-Rule", "hungarian_rule", False),
                    ("NeuralCoMapping", "neuralcomapping", True),
                    ("Owned-RL", "owned_rl", True),
                ]:
                    fs = _collect_panel_files("ext_cross_domain", ds, slug, R, env_seeds, map_dirs, t_name, disp)
                    arm_git = expected_cpu_eval_git
                    st, ep_map = validate_and_agg_arm(
                        fs, table=t_name, arm=disp, expected_count=n_maps * len(env_seeds),
                        validator=validator, allow_legacy=False, expected_git_commit=arm_git,
                        require_checkpoint_sha=req_ckpt, expected_checkpoint_sha256=_expected_ckpt_for_arm(slug, R),
                        require_online_rgbd=False, require_blind_spot_metrics=False,
                        expected_protocol={"robots": R, "scorer": slug, "simulate_comm_delivery": True, "strict_map_delivery": True, "comm_mode": "analytic_default", "comm_fixed_latency_ms": None, "comm_fixed_packet_loss_percent": None, "blind_spot_enabled": False, "sensor_source": "zero_camera"},
                    )
                    rows.append((disp, st, False)); arm_maps.append((disp, ep_map))
                seed_lists = [
                    (f"train_s{k}", _collect_panel_files(
                        "ext_cross_domain", ds, f"ours_v13_s{k}", R, [env_seeds[k - 1]], map_dirs,
                        t_name, f"Ours (train_s{k}, env_s{env_seeds[k - 1]})",
                    ))
                    for k in (1, 2, 3)
                ]
                ckpt_by_seed = {
                    f"train_s{k}": expected_ckpts[f"ours_v13:train_s{k}"]
                    for k in (1, 2, 3) if f"ours_v13:train_s{k}" in expected_ckpts
                } or None
                st, u_map = validate_and_agg_seeds(
                    seed_lists, table=t_name, arm="本文方法（Ours, camera_kept=False）",
                    expected_seeds=3, expected_count_per_seed=n_maps, validator=validator,
                    allow_legacy=False, expected_git_commit=expected_cpu_eval_git, require_checkpoint_sha=True,
                    expected_checkpoint_sha256_by_seed=ckpt_by_seed, require_online_rgbd=False,
                    require_blind_spot_metrics=False, pairing_mode="diagonal",
                    expected_model_git_commit=expected_model_git,
                    checkpoint_provenance=ckpt_provenance,
                    expected_protocol={"robots": R, "scorer": ("model", "graph", "learned"), "simulate_comm_delivery": True, "strict_map_delivery": True, "comm_mode": "analytic_default", "comm_fixed_latency_ms": None, "comm_fixed_packet_loss_percent": None, "blind_spot_enabled": False, "sensor_source": "zero_camera", "camera_features_active": False, **_LEARNED_DEBIAS_HYST_PROTO},
                )
                rows.append(("本文方法（Ours, camera_kept=False）", st, True)); arm_maps.append(("本文方法（Ours, camera_kept=False）", u_map))
                validate_group_pairing(arm_maps, table=t_name, ref_arm="Hungarian-Rule", validator=validator)
                t7_groups.append((f"{ds_label} — {R} 机", rows))
                all_metrics[t_name] = {n: s for n, s, _ in rows}
        m, h, t = build_table(
            "表 7",
            "跨域静态地图迁移验证（Radish 真实 2D SLAM 地图 + TartanAir Factory 合成切片图，非真机实车部署）",
            STD_SUPER, STD_HEADERS, STD_SPECS, t7_groups, "formal_ext_xdom",
            "仅验证纯拓扑评分器跨地图几何域迁移能力（camera_kept=False，仍运行于 Lite 2D 仿真后端，不替代实体机器人部署验证）。",
            strict=False,
        )
        md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    validator.raise_if_failed()
    if args.validate_only:
        print(f"VALIDATION PASSED (formal mode, strict={strict}): 0 issues.")
        return

    out_dir = args.out_dir or os.path.dirname(OUT_JSON)
    os.makedirs(out_dir, exist_ok=True)
    out_md = os.path.join(out_dir, "paper_tables_formal.md")
    out_tex = os.path.join(out_dir, "paper_tables_formal.tex")
    out_json = os.path.join(out_dir, "paper_tables_formal_metrics.json")
    all_metrics["paired_building_stats"] = paired_building_stats
    all_metrics["protocol_metadata"] = {
        "mode": "formal",
        "expected_git_commit": expected_git,
        "env_seeds": env_seeds,
        "blindspot_counts": {k: len(v) for k, v in blind_spot_scenes.items()},
        "blindspot_total": sum(len(v) for v in blind_spot_scenes.values()),
        "standard_total": 358,
    }
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_sections))
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_sections))
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    print("WROTE:", out_md)
    print("WROTE:", out_tex)
    print("WROTE:", out_json)


def main(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    strict = STRICT_TABLE_VALIDATION and not args.allow_incomplete
    allow_legacy = bool(args.allow_legacy)
    expected_git = args.expected_git_commit
    validator = ValidationCollector(strict=strict)
    blind_spot_scenes = load_precommitted_blind_spot_scenes(args.blind_spot_scene_list_json)

    if not allow_legacy:
        return _run_formal_tables(args, validator, blind_spot_scenes)

    # Legacy v12d / Dev16 archival inspection ONLY (requires explicit --allow-legacy)
    if args.blind_spot_scene_list_json is None:
        blind_spot_scenes = dict(blind_spot_scenes)
        blind_spot_scenes["mp3d"] = LEGACY_MP3D_LOCALE_69_SCENES
        blind_spot_scenes["hssd"] = LEGACY_HSSD_103_SCENES

    root_dir = str(args.results_root or ROOT)
    P = f"{root_dir}/" + os.environ.get("C2_LEGACY_NODE_A", "node_a")
    X = f"{root_dir}/" + os.environ.get("C2_LEGACY_NODE_B", "node_b")
    A = f"{root_dir}/" + os.environ.get("C2_LEGACY_NODE_C", "node_c")
    all_metrics = {}
    paired_building_stats: Dict[str, Dict[str, Dict[str, float]]] = {}

    md_sections = [
        "# 论文实验设计、指标定义与最终三线表（中文论文正式版）",
        "",
        "> **开源代码仓库**：https://github.com/jiajuns/C-2_EXPLORE &emsp;|&emsp; **冻结模型权重（Release v1.0.0）**：https://github.com/jiajuns/C-2_EXPLORE/releases/tag/v1.0.0",
        "",
        "## 一、实验总体设计与统一评测协议",
        "",
        "1. **数据集划分与设计**：所有模型权重与视觉先验参数在 HM3D 训练集（45 个室内场景，共收集 2,855 个多机反事实决策样本）上训练；视觉风险映射参数与四类盲区触发阈值通过将 45 个训练场景互不重叠地均分为 3 组（每次用 30 个场景微调分割网络、对留出的 15 个未见场景生成语义预测，轮换三次后获得无重叠的未见预测结果）拟合后冻结。评测覆盖 4 个完全未见数据集：**HM3D Dev-16**（16 场 × 10 组配对环境随机种子）、**MP3D**（90 场，其中 69 场为预先固定的、与算法无关的含四类盲区足迹与视觉缓存场景子集）、**HM3D-val**（100 场，其中 25 场为预固定盲区子集）和 **HSSD**（168 场，其中 103 场为预固定盲区子集）。",
        "2. **真实物理与通信仿真协议**：全部对比方法在完全一致的协议下评测（`LITE_LIDAR_FIX=1`，`guohua_v3_frontier_navmesh`，单回合上限 30 决策步，融合覆盖率达 95% 提前终止，开启严格地图通信交付与实时资源信念，统一采用匈牙利算法解码），并在每组评测中严格配对相同的场景顺序、环境随机种子（`eval_seed` / `scene_seed`）与机器人初始位姿（`initial_pose_sha256`）。四类激光盲区（透明玻璃、地面落差、悬空障碍、低矮障碍）由 3D 场景网格自动投影生成真值掩码作为底层物理裁判：二维平面激光感知（对应单线激光或如 Livox Mid-360 等三维激光经固定高度切片投影构建的 2D 占据建图）无法可靠感知上述盲区，机器人驶入透明/悬空/低矮盲区触发物理碰撞停机与罚时，驶入地面落差触发跌落并永久失效。**随机种子口径区分**：环境随机种子（控制初始位姿与通信仿真随机性）在全部对比算法间严格一致；本文方法额外对 **3 个独立训练随机种子** 分别在同一配对环境集合上评测，并报告跨 3 个训练随机种子的 **均值 ± 标准差**。",
        "",
        "## 二、各组实验的具体设计与核心验证目的",
        "",
        "| 实验 / 表号 | 具体实验设计 | 核心验证目的（为了证明什么） |",
        "| :--- | :--- | :--- |",
        "| **主实验一（表 1）**<br>四类盲区主对比 | 在 HM3D Dev-16（16 场 × 10 环境随机种子 × 3R/5R = 160 回合/训练种子）真实盲区动力学下，对标 7 个纯激光外部算法（经典规划 `Cost-Utility/Auction/RRT-Assigner/CoExplore-Rank/Hungarian-Rule`、图学习 `NeuralCoMapping`、多机强化学习 `Owned-RL`）及 2 个视觉感知对照（`Hungarian-Rule + SegFormer` 硬掩码、同配 `SPCR` 语义记忆的 `Hungarian-Rule + SPCR`）。 | **证明两点**：① 本文方法在真实四类盲区中能同时大幅提升探索覆盖率与安全性（碰撞停机与时间损失腰斩）；② 即使把同一套 `SPCR` 语义记忆插件公平赋予规则基线，本文学习评分器依然显著领先，排除“仅靠外挂记忆提分”的质疑。 |",
        "| **主实验二（表 2）**<br>跨数据集四类盲区零样本泛化 | 将在 HM3D 训练集上训练好的评分器与视觉先验直接迁移至预固定、与算法无关的 MP3D（69/90 场）、HM3D-val（25/100 场）、HSSD（103/168 场）含视觉缓存四类盲区场景子集（3R/5R），严格配对对比外部纯激光基线与视觉硬掩码基线。 | **证明跨数据集泛化与硬掩码失效机理**：验证数据驱动视觉先验 + 风险分级约束松弛（SPCR）在全新建筑风格与传感器分布下无需微调即可稳定降碰撞、提覆盖；同时揭示朴素视觉硬掩码跨数据集因过度封路导致覆盖率下降的缺陷。 |",
        "| **主实验三（表 3）**<br>跨数据集标准无盲区非退化与规模扩展 | 在完全无盲区的标准探索协议下，在 MP3D（90 场）、HM3D-val（100 场）、HSSD（168 场）上跨 **3 / 5 / 7 / 10 机**四档团队规模汇总评测（共 4,296 回合/方法组），横向对标 12 个外部算法（含 9B 大语言模型规划器 `LLM-CoNavGPT`）；本文方法推理期关闭视觉输入。 | **证明非退化与强扩展性**：验证针对盲区安全的训练配方不会损害常规无盲区场景的探索性能——在 HM3D-val 与 HSSD 上取得最高覆盖达成率，在 MP3D 上与最优规则基线 `Hungarian-Rule` 基本持平（Reach@95 71.02% vs. 71.67%，−0.65 pp）且优于其余经典、多机 RL 与 9B LLM 规划器，并随 3→10 机规模单调提速。 |",
        "| **消融实验一（表 4）**<br>评分器核心组件重训消融 | 分别移除评分器训练期的 4 个核心模块——① 视觉特征与风险头、② 反事实多机联合分支监督、③ 四个物理后果预测头损失、④ 联合分配对比损失——在完全相同的 2,855 样本与 3-epoch 配方下各自独立重训 3 个训练随机种子（共 12 个重训模型），并在 HM3D Dev-16 全量（16 场 × 10 环境种子）上采用**带 SPCR（协议 A）**与**纯评分器无 SPCR（协议 B）**双口径评测。 | **证明每个训练模块的独立必要性**：通过双口径对照消除推理期记忆插件的遮蔽效应，定量隔离四个核心训练组件对覆盖率、探索效率与多机强协同（5R）的净贡献。 |",
        "| **消融实验二（表 5）**<br>SPCR 记忆与规划机制拆解 | 固定同一套评分器权重（零重训），在 HM3D Dev-16 全量上依次对比：① 无语义记忆（纯激光规划）、② 视觉硬掩码二值避障、③ 仅视觉先验 + 风险分级约束松弛（关闭在线碰撞扩散）、④ 完整交互式语义记忆（开启碰撞触发对象级扩散），并与同配完整记忆的规则基线对照。 | **证明推理期各子机制的递进增益**：清晰拆解“为什么硬掩码会伤覆盖”“数据驱动视觉先验 + 风险分级松弛如何兼顾安全与可达性”以及“碰撞触发全队语义扩散带来的额外安全与覆盖增益”。 |",
        "| **消融实验三（表 6a & 6b）**<br>预测头离线精度与校准评估 | 在未见开发集（168 决策快照）上离线评测四个物理后果预测头（覆盖增益、执行行程、通信风险、物理切换）的回归误差与同行排序准确率，以及视觉风险头在路径/终点/玻璃/不可达和四类机制上的 ROC-AUC 与期望校准误差（ECE）。 | **证明内部表征的物理一致性与概率可信度**：验证评分器的提升并非黑箱过拟合，而是源于更准确的物理后果预测与经过良好校准（ECE 降低 3–4 倍）的风险估计。 |",
        "",
        "## 三、评价指标定义与计算公式",
        "",
        "| 指标名称 | 所属类别 | 物理含义 | 计算公式 / 口径 |",
        "| :--- | :---: | :--- | :--- |",
        "| **最终真实覆盖率 (Cov, % ↑)** | 探索性能 | 回合结束时全队真实观测覆盖的自由空间占比 | $\\text{Cov}_T = \\frac{|\\mathcal{F}_{\\text{known}}(T) \\cap \\mathcal{F}_{\\text{free}}|}{|\\mathcal{F}_{\\text{free}}|} \\times 100\\%$（$\\mathcal{F}_{\\text{free}}$ 为连通且无落差、无低矮障碍的真实可通行自由栅格） |",
        "| **95%/90% 达成率 (Reach@95/90, % ↑)** | 探索性能 | 在 30 步内真实覆盖率达到 95% 或 90% 的回合占比 | $\\text{Reach}@\\theta = \\frac{1}{N}\\sum_{i=1}^{N}\\mathbb{I}(\\max_{t \\le T}\\text{Cov}_t^{(i)} \\ge \\theta) \\times 100\\%$ |",
        "| **覆盖曲线面积 (覆盖 AUC, pp ↑)** | 探索性能 | 覆盖率随环境物理时间增长的归一化曲线下面积，综合反映探索速度与覆盖度 | $\\text{AUC} = \\frac{100}{\\tau_{\\text{end}}}\\sum_{t=1}^{T_{\\text{end}}}\\frac{\\text{Cov}_{t-1}+\\text{Cov}_t}{2}(\\tau_t - \\tau_{t-1})$（$\\tau_t$ 为第 $t$ 步末累计环境物理时间，梯形积分） |",
        "| **总探索路径 (Path, m ↓)** | 探索效率 | 全队 $R$ 台机器人在单回合内沿实际执行轨迹行驶的总弧长 | $\\text{Path} = \\sum_{r=1}^{R}\\sum_{t=1}^{T_{\\text{end}}} L_{\\text{exec}}(r, t)$（$L_{\\text{exec}}$ 为单步离散路点折线总长，单位：米） |",
        "| **目标切换次数 (Switches ↓)** | 决策稳定性 | 相邻步新目标与原锁定目标距离超 $1.5\\text{ m}$ 的全队累计次数 | $\\text{Switches} = \\sum_{r=1}^{R}\\sum_{t=1}^{T_{\\text{end}}}\\mathbb{I}(\\|g_r(t)-g_r(t-1)\\|_2 > 1.5\\text{ m})$ |",
        "| **碰撞停机次数 (ColStop ↓)** | 盲区安全 | 激光漏检玻璃/悬空/低矮障碍导致物理碰撞停机重规划的全队累计次数 | 单回合全队物理碰撞停机总次数，跨回合取均值 |",
        "| **失效机器人数 (Disabled ↓)** | 盲区安全 | 驶入未避让地面落差（负障碍）跌落并永久丧失行动能力的机器人台数 | 单回合全队永久失效机器人总台数，跨回合取均值 |",
        "| **盲区时间损失 (TimeLost, s ↓)** | 盲区安全 | 因盲区碰撞停机、恢复罚时及卡停等待造成的全队累计时间损耗 | 单回合全队盲区碰撞与停滞罚时总和（秒），跨回合取均值 |",
        "| **归一化误差 (RMSE/$\\sigma$ ↓) / MAE ↓** | 预测头精度 | 后果头回归误差（除以真值标准差归一化，$<1$ 优于均值基线） | $\\text{RMSE}/\\sigma = \\sqrt{\\frac{1}{M}\\sum(\\hat{y}_j-y_j)^2}/\\text{Std}(y)$，$\\text{MAE}=\\frac{1}{M}\\sum|\\hat{y}_j-y_j|$ |",
        "| **排序准确率 (Rank, % ↑)** | 预测头精度 | 同机器人候选前沿对中，预测大小关系与真值一致的比例 | $\\text{RankAcc} = \\frac{1}{|\\mathcal{P}|}\\sum_{(j,k)\\in\\mathcal{P}}\\mathbb{I}((\\hat{y}_j-\\hat{y}_k)(y_j-y_k)>0)\\times 100\\%$ |",
        "| **风险判别 (ROC-AUC ↑)** | 风险头评估 | 风险头给真实危险前沿对打分高于安全前沿对的概率 | 标准二分类 ROC 曲线下面积（$0.5$ 为随机，$1.0$ 为完美区分） |",
        "| **期望校准误差 (ECE ↓)** | 风险头评估 | 预测风险概率与真实碰撞发生频率的一致性误差（越小越可信） | $\\text{ECE} = \\sum_{b=1}^{B}\\frac{|B_b|}{M}|\\text{acc}(B_b)-\\text{conf}(B_b)|$ |",
        "",
        "> *统一说明：全部对比方法共享完全配对的环境随机种子与机器人初始位姿；本文方法（Ours）所有指标均报告 3 个独立训练随机种子的 **均值 ± 标准差**；`↑` 表示越高越好，`↓` 表示越低越好；同组最优值均**加粗**标注。*",
        "",
    ]
    html_sections = []
    tex_sections = [
        "% 中文论文正式三线表（XeLaTeX + ctex + booktabs）",
        "% 需引入宏包：\\usepackage{booktabs,graphicx,xcolor,colortbl}",
        "",
    ]

    BS_SUPER = [("", 1), ("探索性能", 5), ("盲区安全性", 3)]
    BS_HEADERS = ["方法", "95%达成率(%) ↑", "90%达成率(%) ↑", "最终覆盖率(%) ↑", "覆盖AUC ↑", "总路径(m) ↓", "碰撞停机 ↓", "失效机数 ↓", "时间损失(s) ↓"]
    BS_SPECS = [
        ("r95", 2, True), ("r90", 2, True), ("cov", 1, True), ("auc", 2, True),
        ("path", 1, False), ("cstop", 2, False), ("disab", 3, False), ("tlost", 1, False),
    ]

    # =========================================================================
    # 表 1：四类激光盲区主对比实验（HM3D Dev-16）
    # =========================================================================
    t1_groups = []
    for R in (3, 5):
        t1_name = f"table1_bsdev_{R}r"
        t1_single_specs = [
            ("Cost-Utility（纯激光）", f"{P}/v12d_final/bsdev_extbase/costutil_{R}r/s*/i*/episode_*.json"),
            ("Auction（纯激光）", f"{P}/v12d_final/bsdev_extbase/auction_{R}r/s*/i*/episode_*.json"),
            ("RRT-Assigner（纯激光）", f"{P}/v12d_final/bsdev_extbase/rrt_assigner_{R}r/s*/i*/episode_*.json"),
            ("CoExplore-Rank（纯激光）", f"{P}/v12d_final/bsdev_extbase/coexplore_rank_{R}r/s*/i*/episode_*.json"),
            ("Hungarian-Rule（纯激光）", f"{P}/v12d_bsdev/hungarian_rule_{R}r/s*/i*/episode_*.json"),
            ("NeuralCoMapping（纯激光）", f"{P}/v12d_final/bsdev_extbase/neuralcomapping_{R}r/s*/i*/episode_*.json"),
            ("Owned-RL（纯激光）", f"{P}/v12d_final/bsdev_extbase/owned_rl_{R}r/s*/i*/episode_*.json"),
            ("Hungarian-Rule + SegFormer（硬掩码）", f"{P}/v12d_final/bsdev_extbase/hungarian_rule+segft_{R}r/s*/i*/episode_*.json"),
            ("Hungarian-Rule + SPCR（公平对照）", f"{P}/v12d_final/bsdev_abl_extra/hungarian_rule_learned_v2_{R}r/s*/i*/episode_*.json"),
        ]
        rows = []
        arm_maps = []
        t1_arm_files: Dict[str, List[str]] = {}
        for disp, pat in t1_single_specs:
            fs = sorted(glob.glob(pat))
            t1_arm_files[disp] = fs
            is_vision = ("SegFormer" in disp) or ("SPCR" in disp)
            is_learned = ("NeuralCoMapping" in disp) or ("Owned-RL" in disp)
            st, ep_map = validate_and_agg_arm(
                fs,
                table=t1_name,
                arm=disp,
                expected_count=160,
                validator=validator,
                expected_scene_indices=DEV16_SCENE_INDICES,
                allow_legacy=allow_legacy,
                expected_git_commit=expected_git,
                require_checkpoint_sha=(is_learned and not allow_legacy),
                require_online_rgbd=(is_vision and not allow_legacy),
                require_blind_spot_metrics=not allow_legacy,
            )
            rows.append((disp, st, False))
            arm_maps.append((disp, ep_map))

        ours_t1_lists = [
            (f"train_s{s}", sorted(glob.glob(f"{P}/v12d_final/bsdev_learned_v2/v12d_s{s}_learned_v2_{R}r/s*/i*/episode_*.json")))
            for s in (1, 2, 3)
        ]
        ours_st, ours_map = validate_and_agg_seeds(
            ours_t1_lists,
            table=t1_name,
            arm="本文方法（Ours）",
            expected_seeds=3,
            expected_count_per_seed=160,
            validator=validator,
            expected_scene_indices=DEV16_SCENE_INDICES,
            allow_legacy=allow_legacy,
            expected_git_commit=expected_git,
            require_checkpoint_sha=not allow_legacy,
            require_online_rgbd=not allow_legacy,
            require_blind_spot_metrics=not allow_legacy,
            pairing_mode="shared",
        )
        rows.append(("本文方法（Ours）", ours_st, True))
        arm_maps.append(("本文方法（Ours）", ours_map))
        validate_group_pairing(arm_maps, table=t1_name, ref_arm="Hungarian-Rule（纯激光）", validator=validator)

        ours_flat = [p for _, fl in ours_t1_lists for p in fl]
        if ours_flat and t1_arm_files.get("Hungarian-Rule（纯激光）"):
            b_ours = aggregate_per_building(ours_flat, strict_metrics=not allow_legacy)
            for ref_name in ("Hungarian-Rule（纯激光）", "Hungarian-Rule + SPCR（公平对照）"):
                rfiles = t1_arm_files.get(ref_name) or []
                if rfiles:
                    b_ref = aggregate_per_building(rfiles, strict_metrics=not allow_legacy)
                    paired_building_stats[f"{t1_name}__vs__{ref_name}"] = {
                        mk: paired_building_bootstrap_ci(b_ours, b_ref, mk)
                        for mk in ("r95", "cov", "cstop", "tlost")
                    }

        t1_groups.append((f"{R} 机协同（16 场景 × 10 环境随机种子 = 160 回合/训练种子）", rows))
        all_metrics[t1_name] = {n: s for n, s, _ in rows}

    m, h, t = build_table(
        "表 1",
        "HM3D 开发集四类激光盲区环境下的多机探索主对比结果",
        BS_SUPER, BS_HEADERS, BS_SPECS, t1_groups, "main_bsdev",
        "在 16 个未见室内场景 × 10 组配对环境随机种子（30 步、真实碰撞与跌落失效动力学）下评测；本文方法额外跨 3 个独立训练随机种子报告均值 ± 标准差（每档 3 × 160 = 480 回合），视觉风险先验与触发阈值仅在训练集内部交叉验证拟合后冻结，同组最优加粗。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    # =========================================================================
    # 表 2：三大外部测试集四类激光盲区零样本跨数据集泛化
    # =========================================================================
    t2_groups = []
    for ds, ds_label in [
        ("mp3d", "MP3D（69/90 预固定盲区场景）"),
        ("hm3dval", "HM3D-val（25/100 预固定盲区场景）"),
        ("hssd", "HSSD（103/168 预固定盲区场景）"),
    ]:
        # Pre-committed, algorithm-independent scene ID list (never inferred from Ours s3).
        precommitted_dirs = blind_spot_scenes[ds]
        exp_n = len(precommitted_dirs)
        for R in (3, 5):
            t2_name = f"table2_ext_bs4_{ds}_{R}r"

            def collect_precommitted_files(arm_prefix: str, arm_disp: str) -> List[str]:
                fs: List[str] = []
                missing_dirs: List[str] = []
                dup_dirs: List[str] = []
                for idir in precommitted_dirs:
                    mm = sorted(glob.glob(f"{X}/bs4_test_lf/{ds}/{arm_prefix}_{R}r/s0/{idir}/episode_*.json"))
                    if not mm:
                        missing_dirs.append(idir)
                    elif len(mm) > 1:
                        dup_dirs.append(idir)
                        fs.append(mm[0])
                    else:
                        fs.append(mm[0])
                if missing_dirs:
                    validator.record(
                        t2_name,
                        arm_disp,
                        f"missing {len(missing_dirs)}/{exp_n} pre-committed blind-spot scene(s): {missing_dirs[:5]}.",
                    )
                if dup_dirs:
                    validator.record(
                        t2_name,
                        arm_disp,
                        f"duplicate episode files in {len(dup_dirs)} pre-committed scene(s): {dup_dirs[:5]}.",
                    )
                return fs

            rows = []
            arm_maps = []
            t2_arm_files: Dict[str, List[str]] = {}
            for disp, prefix in [
                ("Cost-Utility", "costutil"),
                ("Auction", "auction"),
                ("Hungarian-Rule", "hungarian_rule"),
                ("Hungarian-Rule + SegFormer（硬掩码）", "hungarian_rule+segft"),
            ]:
                fs = collect_precommitted_files(prefix, disp)
                t2_arm_files[disp] = fs
                is_vision = "SegFormer" in disp
                st, ep_map = validate_and_agg_arm(
                    fs,
                    table=t2_name,
                    arm=disp,
                    expected_count=exp_n,
                    validator=validator,
                    allow_legacy=allow_legacy,
                    expected_git_commit=expected_git,
                    require_online_rgbd=(is_vision and not allow_legacy),
                    require_blind_spot_metrics=not allow_legacy,
                )
                rows.append((disp, st, False))
                arm_maps.append((disp, ep_map))

            ours_seed_lists = [
                (f"train_s{s}", collect_precommitted_files(f"v12d_s{s}_learned_soft_v2", f"本文方法（Ours） (train_s{s})"))
                for s in (1, 2, 3)
            ]
            ours_st, ours_map = validate_and_agg_seeds(
                ours_seed_lists,
                table=t2_name,
                arm="本文方法（Ours）",
                expected_seeds=3,
                expected_count_per_seed=exp_n,
                validator=validator,
                allow_legacy=allow_legacy,
                expected_git_commit=expected_git,
                require_checkpoint_sha=not allow_legacy,
                require_online_rgbd=not allow_legacy,
                require_blind_spot_metrics=not allow_legacy,
                pairing_mode="shared",
            )
            rows.append(("本文方法（Ours）", ours_st, True))
            arm_maps.append(("本文方法（Ours）", ours_map))
            validate_group_pairing(arm_maps, table=t2_name, ref_arm="Hungarian-Rule", validator=validator)

            ours_flat2 = [p for _, fl in ours_seed_lists for p in fl]
            if ours_flat2 and t2_arm_files.get("Hungarian-Rule"):
                b_ours2 = aggregate_per_building(ours_flat2, strict_metrics=not allow_legacy)
                for ref_name in ("Hungarian-Rule", "Hungarian-Rule + SegFormer（硬掩码）"):
                    rfiles2 = t2_arm_files.get(ref_name) or []
                    if rfiles2:
                        b_ref2 = aggregate_per_building(rfiles2, strict_metrics=not allow_legacy)
                        paired_building_stats[f"{t2_name}__vs__{ref_name}"] = {
                            mk: paired_building_bootstrap_ci(b_ours2, b_ref2, mk)
                            for mk in ("r95", "cov", "cstop", "tlost")
                        }

            t2_groups.append((f"{ds_label} — {R} 机协同（环境种子 s0）", rows))
            all_metrics[t2_name] = {n: s for n, s, _ in rows}

    m, h, t = build_table(
        "表 2",
        "三大外部测试集（MP3D / HM3D-val / HSSD）四类激光盲区零样本跨数据集泛化结果",
        BS_SUPER, BS_HEADERS, BS_SPECS, t2_groups, "cross_dataset_bs4",
        "评测场景列表按三维盲区足迹与 RGB-D 视觉缓存可用性预先固定且与算法无关（MP3D 69/90、HM3D-val 25/100、HSSD 103/168，共 197 场 × 2 档机器人，单组配对环境种子 s0）；所有模型权重与视觉先验均未在目标测试集上微调，本文方法报告 3 个独立训练随机种子的均值 ± 标准差，同组最优加粗。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    # =========================================================================
    # 表 3：三大外部测试集标准无盲区非退化与规模扩展对比
    # =========================================================================
    STD_SUPER = [("", 1), ("覆盖性能", 4), ("效率与稳定性", 2)]
    STD_HEADERS = ["方法", "95%达成率(%) ↑", "90%达成率(%) ↑", "最终覆盖率(%) ↑", "覆盖AUC ↑", "总路径(m) ↓", "目标切换 ↓"]
    STD_SPECS = [
        ("r95", 2, True), ("r90", 2, True), ("cov", 1, True), ("auc", 2, True),
        ("path", 1, False), ("sw", 2, False),
    ]
    t3_groups = []
    std_arms = [
        ("Random", "random"),
        ("Greedy", "greedy"),
        ("MinPos", "minpos"),
        ("RRT-Assigner", "rrt_assigner"),
        ("Cost-Utility", "costutil"),
        ("Auction", "auction"),
        ("Hungarian-Rule", "hungarian_rule"),
        ("CoExplore-Rank", "coexplore_rank"),
        ("PIPE", "pipe"),
        ("NeuralCoMapping", "neuralcomapping"),
        ("Owned-RL", "owned_rl"),
        ("LLM-CoNavGPT（Qwen3.5-9B）", "__llm__"),
    ]
    for ds, exp_n, ds_label in [
        ("mp3d", 360, "MP3D（90 场景 × {3, 5, 7, 10} 机 = 360 回合/训练种子，每场景 1 组配对环境种子）"),
        ("hm3dval", 400, "HM3D-val（100 场景 × {3, 5, 7, 10} 机 = 400 回合/训练种子，每场景 1 组配对环境种子）"),
        ("hssd", 672, "HSSD（168 场景 × {3, 5, 7, 10} 机 = 672 回合/训练种子，每场景 1 组配对环境种子）"),
    ]:
        t3_name = f"table3_ext_std_{ds}"
        rows = []
        arm_maps = []
        for disp, key in std_arms:
            if key == "__llm__":
                pat = f"{A}/test_{ds}_lf/base/llm_conavgpt_*r/i*/episode_*.json"
            else:
                pat = f"{P}/test_{ds}_lf/base/{key}_*r/i*/episode_*.json"
            is_learned = key in ("neuralcomapping", "owned_rl")
            st, ep_map = validate_and_agg_arm(
                glob.glob(pat),
                table=t3_name,
                arm=disp,
                expected_count=exp_n,
                validator=validator,
                allow_legacy=allow_legacy,
                expected_git_commit=expected_git,
                require_checkpoint_sha=(is_learned and not allow_legacy),
            )
            rows.append((disp, st, False))
            arm_maps.append((disp, ep_map))

        ours_st, ours_map = validate_and_agg_seeds(
            [
                (f"train_s{s}", glob.glob(f"{P}/v12d_final/test_{ds}_lf/v12d_s{s}_*r/i*/episode_*.json"))
                for s in (1, 2, 3)
            ],
            table=t3_name,
            arm="本文方法（Ours）",
            expected_seeds=3,
            expected_count_per_seed=exp_n,
            validator=validator,
            allow_legacy=allow_legacy,
            expected_git_commit=expected_git,
            require_checkpoint_sha=not allow_legacy,
            pairing_mode="shared",
        )
        rows.append(("本文方法（Ours）", ours_st, True))
        arm_maps.append(("本文方法（Ours）", ours_map))
        validate_group_pairing(arm_maps, table=t3_name, ref_arm="Hungarian-Rule", validator=validator)

        t3_groups.append((ds_label, rows))
        all_metrics[t3_name] = {n: s for n, s, _ in rows}

    m, h, t = build_table(
        "表 3",
        "三大外部测试集标准无盲区环境下的非退化与多机规模扩展对比结果（3/5/7/10 机汇总）",
        STD_SUPER, STD_HEADERS, STD_SPECS, t3_groups, "cross_dataset_std",
        "在无盲区标准协议下对标 12 个外部经典、图学习、多机强化学习及大语言模型规划方法；严格校验所有方法在同一场景、环境随机种子与初始位姿上配对评测；本文方法推理期关闭视觉输入并报告 3 个独立训练随机种子的均值 ± 标准差，同组最优加粗。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    # =========================================================================
    # 表 4：核心架构重训消融实验
    # =========================================================================
    ABL_HEADERS = ["消融变体"] + BS_HEADERS[1:]
    t4_groups = []
    abl_specs = [
        ("去视觉与风险头（w/o Vision & Hazard）", "ab1_no_vis_haz"),
        ("去反事实联合分支（w/o Counterfactual Branches）", "ab2_exec_only"),
        ("去四类物理后果头（w/o Consequence Heads）", "ab3_no_conseq"),
        ("去联合分配对比损失（w/o Joint Contrastive Loss）", "ab4_no_contrast"),
    ]
    for proto_label, mode in [("协议 A：完整系统（评分器 + SPCR 语义记忆）", "spcr"),
                              ("协议 B：纯评分器（关闭 SPCR，仅激光规划）", "vcnone")]:
        for R in (3, 5):
            t4_name = f"table4_retrain_abl_{mode}_{R}r"
            rows = []
            arm_maps = []
            for disp, arm in abl_specs:
                if mode == "spcr":
                    seed_lists = [
                        (f"train_s{s}", glob.glob(f"{P}/v12d_abl/bsdev_abl/v12d_{arm}_s{s}_{R}r/s*/i*/episode_*.json"))
                        for s in (1, 2, 3)
                    ]
                else:
                    seed_lists = [
                        (f"train_s{s}", glob.glob(f"{P}/v12d_abl/bsdev_abl_vcnone/v12d_{arm}_s{s}_vcnone_{R}r/s*/i*/episode_*.json"))
                        for s in (1, 2, 3)
                    ]
                st, ep_map = validate_and_agg_seeds(
                    seed_lists,
                    table=t4_name,
                    arm=disp,
                    expected_seeds=3,
                    expected_count_per_seed=160,
                    validator=validator,
                    expected_scene_indices=DEV16_SCENE_INDICES,
                    allow_legacy=allow_legacy,
                    expected_git_commit=expected_git,
                    require_checkpoint_sha=not allow_legacy,
                    require_online_rgbd=(mode == "spcr" and not allow_legacy),
                    require_blind_spot_metrics=not allow_legacy,
                    pairing_mode="shared",
                )
                rows.append((disp, st, False))
                arm_maps.append((disp, ep_map))
            if mode == "spcr":
                full_lists = [
                    (f"train_s{s}", glob.glob(f"{P}/v12d_final/bsdev_learned_v2/v12d_s{s}_learned_v2_{R}r/s*/i*/episode_*.json"))
                    for s in (1, 2, 3)
                ]
            else:
                full_lists = [
                    (f"train_s{s}", glob.glob(f"{P}/v12d_bsdev/refiner_v12d_s{s}_camon_{R}r/s*/i*/episode_*.json"))
                    for s in (1, 2, 3)
                ]
            full_st, full_map = validate_and_agg_seeds(
                full_lists,
                table=t4_name,
                arm="本文完整方法（Ours）",
                expected_seeds=3,
                expected_count_per_seed=160,
                validator=validator,
                expected_scene_indices=DEV16_SCENE_INDICES,
                allow_legacy=allow_legacy,
                expected_git_commit=expected_git,
                require_checkpoint_sha=not allow_legacy,
                require_online_rgbd=(mode == "spcr" and not allow_legacy),
                require_blind_spot_metrics=not allow_legacy,
                pairing_mode="shared",
            )
            rows.append(("本文完整方法（Ours）", full_st, True))
            arm_maps.append(("本文完整方法（Ours）", full_map))
            validate_group_pairing(arm_maps, table=t4_name, ref_arm="本文完整方法（Ours）", validator=validator)

            t4_groups.append((f"{proto_label} — {R} 机协同", rows))
            all_metrics[t4_name] = {n: s for n, s, _ in rows}

    m, h, t = build_table(
        "表 4",
        "评分器核心训练组件的重训消融实验结果（HM3D Dev-16，4 臂 × 3 训练随机种子）",
        BS_SUPER, ABL_HEADERS, BS_SPECS, t4_groups, "ablation_retrain",
        "各消融变体均在相同 2,855 训练样本与 3-epoch 配方下独立重训 3 个训练随机种子，在盲区开发集全量（16 场 × 10 环境种子 = 160 回合/训练种子，每行共 480 回合）上以带/不带 SPCR 双口径评测，报告跨 3 个训练种子的均值 ± 标准差；同组最优加粗。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    # =========================================================================
    # 表 5：语义记忆与风险分级约束松弛（SPCR）机制拆解消融
    # =========================================================================
    t5_groups = []
    for R in (3, 5):
        t5_name = f"table5_mem_decomp_{R}r"
        t5_multi = [
            ("无语义记忆（仅激光规划）", [
                (f"train_s{s}", glob.glob(f"{P}/v12d_bsdev/refiner_v12d_s{s}_camon_{R}r/s*/i*/episode_*.json"))
                for s in (1, 2, 3)
            ], False),
            ("视觉硬掩码二值避障（Hard SegFormer Mask）", [
                (f"train_s{s}", glob.glob(f"{P}/v12d_final/bsdev_abl_extra/v12d_s{s}_segformer_{R}r/s*/i*/episode_*.json"))
                for s in (1, 2, 3)
            ], False),
            ("仅视觉先验与分级松弛（SPCR Prior-Only）", [
                (f"train_s{s}", glob.glob(f"{P}/v12d_final/bsdev_abl_extra/v12d_s{s}_prior_only_{R}r/s*/i*/episode_*.json"))
                for s in (1, 2, 3)
            ], False),
            ("本文完整交互语义记忆（Full Interactive SPCR）", [
                (f"train_s{s}", glob.glob(f"{P}/v12d_final/bsdev_learned_v2/v12d_s{s}_learned_v2_{R}r/s*/i*/episode_*.json"))
                for s in (1, 2, 3)
            ], True),
        ]
        rows = []
        arm_maps = []
        for disp, seed_lists, is_ours in t5_multi:
            st, ep_map = validate_and_agg_seeds(
                seed_lists,
                table=t5_name,
                arm=disp,
                expected_seeds=3,
                expected_count_per_seed=160,
                validator=validator,
                expected_scene_indices=DEV16_SCENE_INDICES,
                allow_legacy=allow_legacy,
                expected_git_commit=expected_git,
                require_checkpoint_sha=not allow_legacy,
                require_online_rgbd=("无语义记忆" not in disp and not allow_legacy),
                require_blind_spot_metrics=not allow_legacy,
                pairing_mode="shared",
            )
            rows.append((disp, st, is_ours))
            arm_maps.append((disp, ep_map))

        rule_disp = "规则分配 + 完整交互语义记忆（公平对照）"
        rule_st, rule_map = validate_and_agg_arm(
            glob.glob(f"{P}/v12d_final/bsdev_abl_extra/hungarian_rule_learned_v2_{R}r/s*/i*/episode_*.json"),
            table=t5_name,
            arm=rule_disp,
            expected_count=160,
            validator=validator,
            expected_scene_indices=DEV16_SCENE_INDICES,
            allow_legacy=allow_legacy,
            expected_git_commit=expected_git,
            require_online_rgbd=not allow_legacy,
            require_blind_spot_metrics=not allow_legacy,
        )
        rows.append((rule_disp, rule_st, False))
        arm_maps.append((rule_disp, rule_map))
        validate_group_pairing(arm_maps, table=t5_name, ref_arm=rule_disp, validator=validator)

        t5_groups.append((f"{R} 机协同（16 场景 × 10 环境随机种子）", rows))
        all_metrics[t5_name] = {n: s for n, s, _ in rows}

    m, h, t = build_table(
        "表 5",
        "团队共享交互式语义记忆与风险分级约束松弛（SPCR）的内部机制拆解消融结果",
        BS_SUPER, ABL_HEADERS, BS_SPECS, t5_groups, "ablation_spcr",
        "固定同一套评分器权重（3 个独立训练随机种子），在 HM3D Dev-16 全量（16 场 × 10 配对环境种子）上逐步拆解视觉硬掩码、数据驱动先验+分级约束松弛（关闭在线碰撞扩散）以及完整交互式扩散记忆的净贡献，并与同配完整记忆的规则基线对比；同组最优加粗。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    # =========================================================================
    # 表 6a & 6b：物理后果预测头与视觉风险头离线精度及校准评估
    # =========================================================================
    def load_conseq(name: str) -> Optional[Dict[str, float]]:
        fpath = f"{P}/heads/consequence_{name}.json"
        if not os.path.isfile(fpath):
            validator.record("table6a_consequence_heads", name, f"missing file: {fpath}")
            return None
        with open(fpath, "r", encoding="utf-8") as f:
            d = json.load(f)
        opp = d.get("delta_frontier_opportunity", {})
        trv = d.get("travel_cost", {})
        com = d.get("comm_risk", {})
        swm = (d.get("physical_switch") or {}).get("model_risk", {})
        return {
            "opp_r": float(opp.get("rmse_over_tgt_std", 0.0) or 0.0),
            "opp_mae": float(opp.get("mae", 0.0) or 0.0),
            "trv_r": float(trv.get("rmse_over_tgt_std", 0.0) or 0.0),
            "trv_mae": float(trv.get("mae", 0.0) or 0.0),
            "trv_rk": float(trv.get("row_rank_acc", 0.0) or 0.0) * 100.0,
            "com_r": float(com.get("rmse_over_tgt_std", 0.0) or 0.0),
            "com_rk": float(com.get("row_rank_acc", 0.0) or 0.0) * 100.0,
            "sw_mae": float(swm.get("mae", 0.0) or 0.0),
            "sw_rk": float(swm.get("row_rank_acc", 0.0) or 0.0) * 100.0,
        }

    def load_haz(name: str) -> Optional[Dict[str, float]]:
        fpath = f"{P}/heads/hazard_{name}.json"
        if not os.path.isfile(fpath):
            validator.record("table6b_hazard_head", name, f"missing file: {fpath}")
            return None
        with open(fpath, "r", encoding="utf-8") as f:
            d = json.load(f)
        ch = d.get("channels", {})
        cm = d.get("contact_by_mechanism", {})
        return {
            "lc_auc": float(ch.get("line_contact", {}).get("auc", 0.0)),
            "lc_ece": float(ch.get("line_contact", {}).get("ece", 0.0)),
            "dc_auc": float(ch.get("disk_contact", {}).get("auc", 0.0)),
            "lg_auc": float(ch.get("line_glass", {}).get("auc", 0.0)),
            "un_auc": float(ch.get("unreachable", {}).get("auc", 0.0)),
            "tr_auc": float(cm.get("transparent", {}).get("auc_vs_clean", 0.0)),
            "tr_ece": float(cm.get("transparent", {}).get("ece_on_mech_pairs", 0.0)),
            "ov_auc": float(cm.get("overhang", {}).get("auc_vs_clean", 0.0)),
            "lo_auc": float(cm.get("low", {}).get("auc_vs_clean", 0.0)),
        }

    def mean_dicts(ds_list: List[Optional[Dict[str, float]]], table: str, arm: str) -> Optional[Dict[str, float]]:
        valid = [x for x in ds_list if x is not None]
        if len(valid) != len(ds_list):
            validator.record(table, arm, f"only {len(valid)}/{len(ds_list)} training seed JSON files present.")
        if not valid:
            return None
        keys = valid[0].keys()
        out = {"n_seeds": len(valid)}
        for k in keys:
            vs = [x[k] for x in valid]
            out[k] = sum(vs) / len(vs)
            out[f"{k}_std"] = statistics.stdev(vs) if len(vs) > 1 else 0.0
        return out

    c_rows = [
        ("仅几何预训练骨干（未联合微调后果头）", load_conseq("champion"), False),
        ("冻结后果头（仅训练视觉分支）", load_conseq("v12c"), False),
        ("本文方法（联合训练四后果头与风险头）", mean_dicts([load_conseq(f"v12d_s{s}") for s in (1, 2, 3)], "table6a_consequence_heads", "Ours"), True),
    ]
    h_rows = [
        ("线性风险门控（无 Softplus 校准）", load_haz("v12c"), False),
        ("本文方法（Softplus 单调门控风险头）", mean_dicts([load_haz(f"v12d_s{s}") for s in (1, 2, 3)], "table6b_hazard_head", "Ours"), True),
    ]
    all_metrics["table6a_consequence_heads"] = {n: s for n, s, _ in c_rows}
    all_metrics["table6b_hazard_head"] = {n: s for n, s, _ in h_rows}

    m, h, t = build_table(
        "表 6a",
        "未见开发集（168 决策快照）上四类物理后果预测头的离线预测精度对比",
        [("", 1), ("覆盖增益", 2), ("执行行程", 3), ("通信风险", 2), ("物理切换风险", 2)],
        ["模型配置", "RMSE/σ ↓", "MAE ↓", "RMSE/σ ↓", "MAE(m) ↓", "排序准确率(%) ↑", "RMSE/σ ↓", "排序准确率(%) ↑", "MAE ↓", "排序准确率(%) ↑"],
        [("opp_r", 3, False), ("opp_mae", 3, False),
         ("trv_r", 3, False), ("trv_mae", 3, False), ("trv_rk", 1, True),
         ("com_r", 3, False), ("com_rk", 1, True),
         ("sw_mae", 3, False), ("sw_rk", 1, True)],
        [(None, c_rows)], "offline_consequence_heads",
        "RMSE/σ 为归一化均方根误差，排序准确率为同机器人候选前沿两两相对排序正确率；本文方法为 3 个独立训练随机种子的均值 ± 标准差，最优加粗。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    m, h, t = build_table(
        "表 6b",
        "未见开发集上视觉风险头（Hazard Head）的判别力（AUC）与概率校准误差（ECE）对比",
        [("", 1), ("路径与终点接触通道", 5), ("分盲区机制接触判别", 4)],
        ["风险头配置", "路径接触AUC ↑", "路径接触ECE ↓", "终点接触AUC ↑", "玻璃穿透AUC ↑", "不可达AUC ↑", "透明玻璃AUC ↑", "透明玻璃ECE ↓", "悬空障碍AUC ↑", "低矮障碍AUC ↑"],
        [("lc_auc", 3, True), ("lc_ece", 3, False), ("dc_auc", 3, True),
         ("lg_auc", 3, True), ("un_auc", 3, True), ("tr_auc", 3, True),
         ("tr_ece", 3, False), ("ov_auc", 3, True), ("lo_auc", 3, True)],
        [(None, h_rows)], "offline_hazard_head",
        "Softplus 单调门控风险头（收敛权重 ≈ 0.099）将路径接触 ECE 与透明玻璃 ECE 降低 3–4 倍；报告 3 个独立训练随机种子的均值 ± 标准差，最优加粗。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    # =========================================================================
    # 表 7：基于三大公开真实机器人 2D 激光 SLAM 静态地图的 9 算法零样本闭环仿真对比
    # =========================================================================
    PUB_ROOT = os.path.join(_DEFAULT_BASE, "real_rosbag_test", "real_radish_runs")
    pub_maps = [
        ("fr079", "Freiburg Building 079（398.2 m², 0.10 m/格, 弗赖堡大学 Pioneer 2DX 静态 2D SLAM 地图）"),
        ("intel", "Intel Research Lab（512.0 m², 0.10 m/格, 西雅图英特尔实验室 Pioneer 2DX 静态 2D SLAM 地图）"),
        ("mit", "MIT CSAIL（753.2 m², 0.10 m/格, 麻省理工教学楼静态 2D SLAM 地图）"),
    ]
    pub_arms = [
        ("Greedy", ["greedy"], False),
        ("MinPos", ["minpos"], False),
        ("RRT-Assigner", ["rrt_assigner"], False),
        ("Cost-Utility", ["costutil"], False),
        ("Auction", ["auction"], False),
        ("Hungarian-Rule", ["hungarian_rule"], False),
        ("CoExplore-Rank", ["coexplore_rank"], False),
        ("PIPE", ["pipe"], False),
        ("本文方法（C²-Explore）", ["ours_s1", "ours_s2", "ours_s3"], True),
    ]
    t7_groups = []
    for mkey, mlabel in pub_maps:
        t7_name = f"table7_real_radish_{mkey}"
        rows = []
        arm_maps = []

        def collect_radish_files(arm_key: str, arm_disp: str) -> List[str]:
            present: List[str] = []
            missing: List[str] = []
            for R in (3, 5):
                for s in (0, 1, 2):
                    fp = f"{PUB_ROOT}/{mkey}/{arm_key}_{R}r/s{s}/episode_0000.json"
                    if os.path.isfile(fp):
                        present.append(fp)
                    else:
                        missing.append(f"{R}r/s{s}")
            if missing:
                validator.record(
                    t7_name,
                    arm_disp,
                    f"missing {len(missing)}/6 episode file(s): {missing}.",
                )
            return present

        for disp, keys, is_ours in pub_arms:
            if len(keys) == 1:
                fs = collect_radish_files(keys[0], disp)
                st, ep_map = validate_and_agg_arm(
                    fs,
                    table=t7_name,
                    arm=disp,
                    expected_count=6,
                    validator=validator,
                    allow_legacy=allow_legacy,
                    expected_git_commit=expected_git,
                )
            else:
                seed_lists = [
                    (k, collect_radish_files(k, f"{disp} ({k})"))
                    for k in keys
                ]
                st, ep_map = validate_and_agg_seeds(
                    seed_lists,
                    table=t7_name,
                    arm=disp,
                    expected_seeds=len(keys),
                    expected_count_per_seed=6,
                    validator=validator,
                    allow_legacy=allow_legacy,
                    expected_git_commit=expected_git,
                    require_checkpoint_sha=not allow_legacy,
                    pairing_mode="shared",
                )
            rows.append((disp, st, is_ours))
            arm_maps.append((disp, ep_map))

        validate_group_pairing(arm_maps, table=t7_name, ref_arm="Hungarian-Rule", validator=validator)
        t7_groups.append((mlabel, rows))
        all_metrics[t7_name] = {n: s for n, s, _ in rows}

    m, h, t = build_table(
        "表 7",
        "基于公开真实机器人 2D 激光 SLAM 静态地图（Radish / AIS Freiburg）的 9 算法零样本闭环仿真对比（3 机与 5 机汇总）",
        STD_SUPER, STD_HEADERS, STD_SPECS, t7_groups, "real_radish_slam_bench",
        "在三个公开真实机器人 2D 激光 SLAM 数据集（Radish / AIS Freiburg / 波恩大学 IPB）重建的静态二维占据栅格地图上开展多机闭环探索仿真评测（非真机硬件在环部署；30 步固定决策预算、零微调跨尺度推理，每张地图覆盖 {3, 5} 机 × 3 组配对环境随机种子 s0/s1/s2 = 6 回合/训练种子）；本文方法报告 3 个独立训练随机种子的均值 ± 标准差（每地图 18 回合），同组最优加粗。",
        strict=False,
    )
    md_sections.append(m); html_sections.append(h); tex_sections.append(t)

    all_metrics["paired_building_stats"] = paired_building_stats
    if paired_building_stats:
        md_sections.append("## 建筑级配对统计检验（10,000 次 Cluster Bootstrap 95% CI 与双侧 Wilcoxon 检验）")
        md_sections.append("")
        md_sections.append("| 对照组 | 建筑数 | ΔReach@95 (95% CI, p) | ΔCov (95% CI, p) | ΔColStop (95% CI, p) | ΔTimeLost (95% CI, p) |")
        md_sections.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for cmp_key, mdict in sorted(paired_building_stats.items()):
            n_b = next(iter(mdict.values()))["n_buildings"]
            def _fci(k: str) -> str:
                r = mdict[k]
                return f"{r['mean_diff']:+.2f} [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}] (p={r['wilcoxon_p']:.4g})"
            md_sections.append(f"| `{cmp_key}` | {n_b} | {_fci('r95')} | {_fci('cov')} | {_fci('cstop')} | {_fci('tlost')} |")
        md_sections.append("")

    # Fail closed BEFORE writing any output files when strict validation detects issues.
    validator.raise_if_failed()
    if args.validate_only:
        print("VALIDATION PASSED (validate-only mode; no output files written).")
        return

    # Append all 6 publication figures to Markdown & HTML -> PDF
    fig_specs = [
        ("附图 1", "典型真实三维扫描室内建筑俯视实景（去天花板）与对应二维占据栅格地图（HM3D 与 Matterport3D）",
         "paper_figures/fig0_real_3d_topdown_overview.png",
         "展示评测基准中 4 个真实三维扫描室内建筑的去天花板彩色俯视实景（上排）及对应二维激光平面占据栅格（下排），直观呈现多居室狭窄走廊、餐桌悬空障碍、玻璃隔断与复杂多环拓扑结构。"),
        ("图 1", "安全–覆盖帕累托前沿对比（HM3D Dev-16 与跨数据集零样本 MP3D / HSSD）",
         "paper_figures/fig1_pareto_safety_coverage.png",
         "横轴为单回合平均盲区碰撞停机次数（越左越安全），纵轴为 95% 覆盖达成率（越上越强）。（a）HM3D Dev-16 开发集：深蓝五角星为本文方法（Ours），浅蓝方块为公平挂载 SPCR 记忆的规则对照（Rule+SPCR），红菱形为视觉硬掩码（Hard Mask），右侧聚集的圆点簇分别为 7 个纯激光基线（Cost-Utility、Auction、RRT-Assigner、CoExplore-Rank、Hungarian-Rule、NeuralCoMapping 与 Owned-RL）在 3 机（中下簇）与 5 机（右上簇）下的评测结果；（b）跨数据集零样本评测（MP3D / HSSD）：颜色区分方法（蓝=Ours、红=SegFormer 硬掩码、绿=纯激光 Hungarian-Rule），形状区分测试组（○ MP3D-3R、□ MP3D-5R、△ HSSD-3R、▽ HSSD-5R），虚线箭头指示同组测试由纯激光升级至本文方法的安全–覆盖同步跃迁。两图中视觉硬掩码均因误报封路导致覆盖率显著下滑，仅本文方法在全部测试组上独占左上角帕累托最优前沿。"),
        ("图 2", "真实探索覆盖率随决策步演化曲线（均值与 95% 置信区间阴影带）",
         "paper_figures/fig2_coverage_curves.png",
         "展示 HM3D Dev-16（3 机/5 机）与 HSSD 跨数据集零样本（3 机，103 场）前 30 步覆盖率动态增长过程；视觉硬掩码在中后期明显平台卡死，本文方法全程最陡峭并最快冲顶。"),
        ("图 3", "四类激光盲区分机制危险事件分解堆叠对比",
         "paper_figures/fig3_hazard_mechanism_breakdown.png",
         "将单回合盲区危险事件拆解为透明玻璃、悬空障碍、低矮障碍与地面落差四类；本文方法在开发集与跨数据集零样本上均实现四类盲区全面压降。"),
        ("图 4", "标准无盲区场景下 3 → 10 机团队规模扩展曲线（MP3D / HM3D-val / HSSD）",
         "paper_figures/fig4_team_scalability.png",
         "验证盲区安全感知训练在常规无盲区场景下未引起整体性能退化：在 HM3D-val 与 HSSD 上取得最高 95% 覆盖达成率，在 MP3D 上与最优规则基线 Hungarian-Rule 接近（71.02% vs. 71.67%，−0.65 个百分点），并在三大数据集上均显著优于多机强化学习（Owned-RL）、图学习（NeuralCoMapping）及 9B 大语言模型规划器。"),
        ("图 5", "推理期 SPCR 三层机制递进拆解与视觉风险头概率校准效果验证",
         "paper_figures/fig5_spcr_ablation_and_calibration.png",
         "左图对比无记忆、硬掩码、先验+分级约束松弛（Prior-Only）与完整交互扩散记忆（Full SPCR）的 5 机 Reach@95 与碰撞停机；右图验证 Softplus 单调门控将风险头 ECE 降低 3–4 倍。"),
        ("图 6", "四类激光盲区真值足迹与训练集拟合视觉先验定性对比（HM3D Dev-16 未见场景）",
         "paper_figures/fig6_footprints4_qualitative.png",
         "展示 4 个未见开发集场景的三维网格自动投影真值掩码（上排）、仅在训练集内部拟合得到的视觉风险先验（中排）及逐格匹配结果（下排），直观呈现桌面悬空、楼梯落差与玻璃隔断的空间定位效果。"),
        ("图 7", "典型四类盲区场景（HM3D-00330, 3 机）真实覆盖率随探索时间演化曲线与 90%–97% 尾部局部放大图",
         "paper_figures/fig7_coverage_vs_time_inset.png",
         "展示同一未见四类盲区场景下各算法覆盖率随真实物理时间（秒）的变化轨迹及 90%–97% 冲刺阶段放大图；本文方法仅用 37.7 s 率先跨过 95% 目标线，较次优方法快 12.8 s 以上，较 Owned-RL 快近 4 倍。"),
        ("图 8", "四个典型未见四类盲区场景的多步探索定性演化对比（平面图、5 个时间步探索进度快照与覆盖曲线）",
         "paper_figures/fig8_qualitative_rollout_timeline.png",
         "左列为场景真实可通行平面图与面积，中列为 Ours、Hungarian-Rule 与 NeuralCoMapping 在 5 个等间隔决策步的真实探索覆盖快照（沙黄色为已探索区域，白色为未探索区域），右列为对应覆盖率曲线；在 HM3D-00105 与 HM3D-00150 等含关键通道盲区场景中，基线停滞于 64%–76%，而本文方法安全穿过瓶颈完成 >95% 探索。"),
        ("图 9", "多机规模扩展性：3 → 10 机探索完工时间（Makespan）分布箱线图（MP3D / HM3D-val / HSSD 汇总）",
         "paper_figures/fig9_scalability_makespan_boxplot.png",
         "统计三大外部测试集共 358 个未见场景 × 3 个独立训练随机种子在不同机器人规模（N = 3, 5, 7, 10）下的完工时间分布；中位数从 3 机的 120.1 s 稳定单调下降至 10 机的 85.0 s（四分位距同步收窄），验证本文方法具有良好的多机并行扩展效率。"),
        ("图 10", "外部仿真三维激光 ROS1 Bag（TartanAir Unreal Engine 合成工业厂房 95.8 m²）静态地图零样本闭环仿真验证（3 机与 5 机）",
         "paper_figures/fig10_rosbag_real_validation.png",
         "基于 CMU AirLab 公开 TartanAir 仿真数据集（Unreal Engine 合成三维激光雷达点云 ROS1 Bag，非真实物理激光雷达）构建的 95.8 m² 工业厂房静态占据栅格地图，直接零样本部署冻结模型开展闭环仿真（80 回合零报错）；本文方法在 3 机与 5 机下均实现 100% 达成 95% 覆盖，且 5 机总探索路径最短（109.7 m）。"),
        ("图 11", "基于三大公开真实机器人 2D 激光 SLAM 静态地图（Intel Lab / Freiburg 079 / MIT CSAIL）的 9 算法零样本闭环仿真对比",
         "paper_figures/fig12_public_ros_benchmark.png",
         "上排（a）展示来自 Radish / AIS Freiburg 官方基准的三个真实物理机器人 2D 激光 SLAM 静态二维占据栅格地图（Intel Research Lab 512.0 m²、Freiburg Building 079 398.2 m²、MIT CSAIL 753.2 m²）；下排（b）为基于 Freiburg 079 静态地图的各算法 30 步闭环仿真覆盖演化曲线（本文方法是唯一突破 95% 覆盖的方法）；（c）为全部 9 个算法在三张静态 SLAM 地图上的 30 步闭环仿真终态覆盖率汇总对比（非真机硬件在环实验）。"),
    ]

    # Build lookup dicts for tables and figures so we can weave prose + tables + figures in formal paper order
    # html_sections order: 0=表1, 1=表2, 2=表3, 3=表4, 4=表5, 5=表6a, 6=表6b, 7=表7
    tbl_md = {
        "t1": md_sections[1], "t2": md_sections[2], "t3": md_sections[3],
        "t4": md_sections[4], "t5": md_sections[5], "t6a": md_sections[6], "t6b": md_sections[7], "t7": md_sections[8],
    }
    tbl_html = {
        "t1": html_sections[0], "t2": html_sections[1], "t3": html_sections[2],
        "t4": html_sections[3], "t5": html_sections[4], "t6a": html_sections[5], "t6b": html_sections[6], "t7": html_sections[7],
    }
    fig_md = {}
    fig_html = {}
    for idx_f, (fid, ftitle, frel, fnote) in enumerate(fig_specs, start=0):
        fkey = f"f{idx_f}"
        fig_md[fkey] = "\n".join([
            f"#### {fid}  {ftitle}",
            "",
            f"![{fid} {ftitle}]({frel})",
            "",
            f"*注：{fnote}*",
            "",
        ])
        max_h = "155mm" if any(k in frel for k in ("fig0", "fig6", "fig8", "fig12", "fig13")) else "135mm"
        fig_html[fkey] = (
            f"<section class='fig-block'>"
            f"<img src='{frel}' style='max-width:100%; max-height:{max_h}; object-fit:contain; display:block; margin:0 auto;' />"
            f"<p class='fig-caption'><b>{fid}</b>&emsp;{ftitle}</p>"
            f"<p class='footnote' style='text-align:center;'>注：{fnote}</p>"
            f"</section>"
        )

    def prose_block(title: str, paragraphs: list[str]):
        md_p = [f"## {title}", ""]
        html_p = [f"<section class='prose-sec'><h2 class='sec-h2'>{title}</h2>"]
        for p in paragraphs:
            md_p.append(p)
            md_p.append("")
            html_p.append(f"<p class='body-p'>{p}</p>")
        html_p.append("</section>")
        return "\n".join(md_p), "\n".join(html_p)

    # Full formal Chinese Academic Experiments Section (Natural IEEE TRO / Chinese Journal Academic Prose)
    sec41_md, sec41_html = prose_block(
        "4.1 实验协议与评测基准",
        [
            "为评估本文提出的反事实后果学习与安全感知多机协同探索方法（<b>C²-Explore</b>）在复杂三维室内环境仿真及公开真实机器人 SLAM 静态地图闭环仿真上的有效性，我们在多个互不相交的室内扫描数据集与公开建图基准上开展了超过 58,900 回合的闭环仿真实验。全部评分器权重均仅在 HM3D 训练集（45 个室内建筑，共 2,855 个多机反事实决策样本）上训练。对于视觉风险分支，语义分割网络输出的是常规物体类别概率而非直接的激光盲区概率；若直接用微调后的分割网络在同一批训练场景上的输出去拟合风险映射与阈值，会因分割网络在训练集上过拟合而导致映射参数与阈值估计产生偏差。为此，我们将 45 个训练场景互不重叠地均分为 3 组（每组 15 个场景）：每次用其中 2 组（30 个场景）微调语义分割网络，并对留出的 1 组未见场景生成语义预测；轮换三次后即可在不引入任何样本重叠的前提下，获得全部 45 个训练场景的未见场景语义预测结果，并据此拟合从语义特征到四类激光盲区风险概率的映射参数，同时以偏重安全召回率的 F2 分数为准则选取各类盲区的触发阈值。上述评分器权重、视觉风险映射参数与触发阈值在 HM3D 训练集上确定后即固定，后续所有未见场景与跨数据集评测均直接沿用该组参数，不再进行目标域微调。",
            "<b>仿真协议与激光盲区物理动力学：</b>评测覆盖 4 个完全未见的真实三维室内数据集：HM3D 开发集（16 个场景 × 10 组配对环境随机种子）、MP3D（90 个场景，其中 69 个为按三维盲区足迹与视觉缓存可用性预先固定、与算法无关的盲区评测子集）、HM3D-val（100 个场景，25 个为预固定盲区子集）与 HSSD（168 个场景，103 个为预固定盲区子集）。所有方法在完全一致的条件下运行，严格校验共享相同的场景列表、环境随机种子（<code>eval_seed</code> / <code>scene_seed</code>）、机器人初始位姿（<code>initial_pose_sha256</code>）、前沿提取与可达性判定规则、底层运动控制器、带时延与丢包的地图通信同步机制以及一对一 Hungarian 分配约束；单回合上限为 30 个宏观决策步，真实融合覆盖率达到 95% 时提前终止。在盲区评测模式下，仿真采用标准二维平面激光感知协议（对应单线二维激光雷达，或如 Livox Mid-360 等三维激光经固定高度切片投影构建 2D 占据栅格时的感知机制），并由真实三维场景网格自动投影得到<b>透明玻璃（Glass）</b>、<b>地面落差（Drop）</b>、<b>悬空障碍（Overhang）</b>与<b>低矮障碍（Low）</b>四类激光感知盲区足迹作为环境物理裁判：机器人驶入玻璃、悬空或低矮障碍区域将触发物理碰撞停机（5.0 s 恢复罚时及 0.3 m 后退重规划），驶入地面落差区域则判定为跌落并永久丧失行动能力。",
            "<b>对比基线与统计口径（训练种子 vs. 环境种子）：</b>我们在统一协议下选取了涵盖六类范式的 14 个对比方法：（1）启发式方法，包括 <b>Random</b>、<b>Greedy</b>（最近前沿分配）与 <b>MinPos</b>（相对距离排序）；（2）经典优化方法，包括 <b>Cost-Utility</b>、<b>Auction</b>（市场竞价分配）与 <b>Hungarian-Rule</b>（人工效用矩阵最优匹配）；（3）采样与排序方法，包括 <b>RRT-Assigner</b> 与 <b>CoExplore-Rank</b>；（4）学习与强化学习方法，包括 <b>PIPE</b>、<b>NeuralCoMapping</b> 与 <b>Owned-RL</b>；（5）大语言模型规划方法 <b>LLM-CoNavGPT（Qwen3.5-9B）</b>；（6）视觉安全感知对照方法，包括直接将语义分割结果二值化为不可通行障碍的 <b>Hungarian-Rule + SegFormer（硬掩码）</b>，以及将本文完整交互语义记忆模块公平赋予规则分配器的 <b>Hungarian-Rule + SPCR（公平对照）</b>。本文严格区分<b>环境随机种子</b>（控制每回合初始位姿与仿真随机性，所有方法完全配对共享）与<b>训练随机种子</b>（控制模型参数初始化与训练采样顺序）：本文方法及表 4 全部重训消融均独立训练 3 个训练随机种子，在同一配对环境集合上分别评测并报告跨 3 个训练随机种子的均值与标准差。",
        ],
    )

    sec42_md, sec42_html = prose_block(
        "4.2 四类激光盲区主对比与安全–覆盖分析",
        [
            "<b>表 1</b> 汇总了 HM3D 开发集四类激光盲区真实动力学下的 3 机与 5 机主对比结果，<b>图 1 – 图 3</b> 分别给出了安全–覆盖帕累托分布、探索覆盖率随决策步的变化曲线以及四类盲区危险事件的机制分解。在 3 机设定下，7 个纯激光基线虽然可获得 76.1%–79.3% 的终态覆盖率，但单回合平均发生 <b>10.26 – 10.87 次</b>盲区碰撞停机与 <b>0.76 – 1.06 台</b>机器人跌落失效，95% 覆盖达成率（Reach@95）仅维持在 18.8%–26.9%；当规模增至 5 机时，纯激光基线的碰撞停机进一步上升至 <b>13.66 – 15.47 次/回合</b>，Reach@95 最高仅为 41.9%。",
            "引入朴素视觉硬掩码（<code>Hungarian-Rule + SegFormer</code>）可将碰撞停机减少约 45%（3 机 5.71 次、5 机 7.52 次），但由于视觉误检容易在狭窄门洞处形成二值封堵，导致 5 机 Reach@95 反而由 41.88% 下降至 <b>35.62%</b>，表现为<b>图 1</b> 左下角所示的保守封路现象。相比之下，<b>C²-Explore（Ours）</b>在安全与覆盖两项指标上同时取得最优：3 机 Reach@95 提升至 <b>36.04% ± 3.15%</b>（较最优纯激光基线提高 9.2 个百分点），5 机 Reach@95 达到 <b>54.79% ± 1.57%</b>（提高 12.9 个百分点），终态覆盖率达 <b>89.67%</b>，同时将碰撞停机降低约一半（5.20 / 6.95 次），盲区时间损失减少超过 50%（降至 <b>37.1 s</b>）。此外，即使将同一套交互语义记忆模块赋予规则基线（<code>Hungarian-Rule + SPCR</code>），其 3 机与 5 机 Reach@95 仍分别为 31.88% 与 44.38%，低于本文方法 <b>4.2 – 10.4 个百分点</b>，表明性能提升来源于反事实后果评分与软安全记忆的协同作用，而非仅依赖外部记忆插件。",
            "<b>典型场景定性演化分析（图 6 – 图 8）：</b><b>图 6</b> 对比了未见开发集场景的三维投影真值与训练集拟合视觉先验，可见桌面悬空、楼梯落差与玻璃隔断均得到了较为准确的空间定位。<b>图 7</b> 显示，在典型盲区场景 <code>HM3D-00330</code>（3 机）中，本文方法在 <b>37.7 s</b> 即达到 95% 覆盖率，较次优基线缩短 12.8 s 以上。<b>图 8</b> 进一步展示了四个典型未见场景的多步探索过程：在 <code>HM3D-00105</code>（悬空桌柜与玻璃位于连接过道，纯激光基线单回合碰撞 28 次、损耗 151.9 s）与 <code>HM3D-00150</code>（走廊楼梯落差导致纯激光基线 3–4 台机器人跌落失效）中，基线方法覆盖率停滞在 64.6%–76.4%，而 C²-Explore 有效规避了通道盲区并完成 95% 以上覆盖。",
        ],
    )

    sec43_md, sec43_html = prose_block(
        "4.3 三大外部数据集四类盲区零样本泛化",
        [
            "为考察方法在不同建筑布局与物体分布下的泛化能力，我们将仅在 HM3D 训练集上冻结的模型权重与视觉先验直接零样本部署至按三维盲区足迹与视觉缓存可用性预先固定且与算法无关的外部盲区测试子集：<b>MP3D</b>（69/90 场景）、<b>HM3D-val</b>（25/100 场景）与 <b>HSSD</b>（103/168 场景），在 3 机与 5 机设定及统一配对环境种子（<code>s0</code>）下进行严格配对评测，结果见<b>表 2</b>。",
            "结果显示，视觉硬掩码方案（<code>Hungarian-Rule + SegFormer</code>）在跨数据集分布偏移下因门洞误封问题加剧，覆盖达成率明显下降——例如在 HSSD 3 机上 Reach@95 由纯激光基线的 53.40% 降至 <b>33.98%</b>，在 MP3D 3 机上降至 15.94%。与之相对，<b>C²-Explore</b> 在全部 3 个外部数据集的 3 机与 5 机评测中均取得最高的 Reach@95、最高的终态覆盖率与最低的碰撞停机次数：在 MP3D 3 机上 Reach@95 达到 <b>30.43%</b>（较最优基线提升 10.1 个百分点），碰撞停机减少超过 48%；在 HSSD 3 机上 Reach@95 达到 <b>58.90%</b>（较硬掩码高出 24.9 个百分点），四类危险事件总数较纯激光基线下降超过 55%（见<b>图 3c</b>）。上述结果验证了软风险先验与分级松弛机制在零样本跨数据集迁移中的鲁棒性。",
        ],
    )

    sec44_md, sec44_html = prose_block(
        "4.4 标准无盲区非退化验证与多机规模扩展性",
        [
            "为确认安全感知训练不会导致常规环境下的探索效率退化，我们在无盲区标准协议下对 MP3D（90 场）、HM3D-val（100 场）与 HSSD（168 场）共计 358 个未见场景进行了评测，并将单一冻结模型零微调扩展至 N ∈ {3, 5, 7, 10} 四档机器人规模，与 12 个外部基线对比，结果如<b>表 3</b> 与<b>图 4、图 9</b> 所示。",
            "在推理期关闭视觉输入后，<b>C²-Explore</b> 在常规无盲区场景下未出现整体性能退化：在 <b>HM3D-val</b>（Reach@95 <b>91.00%</b>，终态覆盖 96.72%）与 <b>HSSD</b>（Reach@95 <b>80.56%</b>，终态覆盖 94.46%）上均取得全部 13 个方法中的最高 95% 覆盖达成率与终态覆盖率；在 <b>MP3D</b> 上，本文方法 Reach@95 为 <b>71.02%</b>（终态覆盖 92.08%），略低于最优经典规则基线 <code>Hungarian-Rule</code>（Reach@95 <b>71.67%</b>，终态覆盖 92.35%，差值 −0.65 个百分点），同时领先于 <code>Auction</code>（70.56%）、<code>Cost-Utility</code>（70.56%）、<code>RRT-Assigner</code>（70.28%），并在全部三个数据集上显著优于学习与强化学习方法（<code>NeuralCoMapping</code>、<code>Owned-RL</code>、<code>PIPE</code>）以及 9B 大语言模型规划器（<code>LLM-CoNavGPT</code> 的 Reach@95 为 50.83%–73.50%，且路径长度明显偏高）。<b>图 9</b> 进一步统计了 358 个场景 × 3 个独立训练随机种子在不同团队规模下的完工时间（Makespan）分布：随着机器人数量由 3 台增至 10 台，中位完工时间从 <b>120.1 s</b> 单调下降至 <b>85.0 s</b>，四分位距同步收窄，表明模型在不同团队规模下具备稳定的协同扩展能力。",
        ],
    )

    sec45_md, sec45_html = prose_block(
        "4.5 消融实验与推理期安全记忆机制拆解",
        [
            "<b>核心训练组件重训消融（表 4）：</b>为分离各训练模块的独立贡献，我们分别移除四个核心组件并在相同训练数据与超参数下各自独立重训 3 个训练随机种子，在开启与关闭推理期视觉记忆两种口径下于相同 16 场景 × 10 配对环境随机种子上完成评测。在 5 机盲区评测中，移除联合分配对比损失（<code>w/o Joint Contrastive Loss</code>）使 Reach@95 下降 <b>4.79 个百分点</b>（54.79% 降至 50.00%）；移除视觉与风险头（<code>w/o Vision & Hazard</code>）使 Reach@95 下降 2.91 个百分点且碰撞停机增加 0.57 次/回合；移除反事实联合分支（<code>w/o Counterfactual Branches</code>）使纯激光口径下的 5 机 Reach@95 下降 <b>6.26 个百分点</b>（51.88% 降至 45.62%）；移除四类物理后果头（<code>w/o Consequence Heads</code>）亦导致终态覆盖率下降与碰撞增加。这表明反事实多分支监督、联合对比损失、物理后果预测与视觉风险学习均为有效组成部分。",
            "<b>推理期 SPCR 机制递进拆解（表 5 与图 5a）：</b>固定同一套冻结评分器权重（3 个独立训练随机种子），我们逐步叠加推理期安全记忆子模块：（1）无记忆纯激光模式下，5 机碰撞停机高达 13.05 次/回合，时间损失为 69.21 s；（2）引入二值硬掩码后碰撞降至 6.64 次，但 Reach@95 因误封通道下降 5.21 个百分点（51.88% 降至 46.67%）；（3）改用本文视觉软先验与风险分级松弛（<code>SPCR Prior-Only</code>）后，Reach@95 回升至 52.50%（+5.83 个百分点）；（4）进一步加入碰撞触发的在线对象级扩散记忆（<code>Full Interactive SPCR</code>）后，5 机 Reach@95 提升至 <b>54.79%</b>，同时碰撞停机进一步降至 <b>6.95 次</b>、时间损失降至 <b>37.10 s</b>，有效缓解了安全性与空间可达性之间的冲突。",
        ],
    )

    sec46_md, sec46_html = prose_block(
        "4.6 物理后果通道与视觉风险头校准评估",
        [
            "<b>物理后果预测头离线评估（表 6a）：</b>在未见开发集的 168 个决策快照上，四个决策耦合后果头的归一化均方根误差（RMSE/σ）均显著低于 1.0，成对排序准确率均高于随机基线（50%）。联合训练四个后果头与视觉风险头后，覆盖增益的 RMSE/σ 从仅几何骨干的 0.81 降至 <b>0.67 ± 0.03</b>；执行行程 RMSE/σ 保持在 <b>0.26</b>，成对排序准确率达 <b>96.4%</b>；通信风险排序准确率达 <b>89.2%</b>，表明辅助通道能够提供具有物理一致性的相对排序信号。",
            "<b>视觉风险头判别力与概率校准（表 6b 与图 5b）：</b>与未校准的线性风险门控相比，本文采用的 Softplus 单调门控风险头（收敛门控权重约为 0.099）将路径接触 ROC-AUC 提升至 <b>0.87</b>、玻璃穿透 AUC 由 0.64 提升至 <b>0.70</b>，同时将路径接触期望校准误差（ECE）由 0.10 降低至 <b>0.03</b>，将透明玻璃 ECE 由 0.35 降低至 <b>0.09</b>（降幅达 3–4 倍）。良好的概率校准为推理期基于风险等级的软松弛决策提供了可靠依据。",
        ],
    )

    def _mget(tbl_key: str, arm_name: str, field: str, fmt: str = ".2f") -> str:
        st = (all_metrics.get(tbl_key) or {}).get(arm_name)
        if not st or field not in st:
            return "N/A"
        return format(st[field], fmt)

    fr_ours_r95 = _mget("table7_real_radish_fr079", "本文方法（C²-Explore）", "r95", ".2f")
    fr_ours_r90 = _mget("table7_real_radish_fr079", "本文方法（C²-Explore）", "r90", ".2f")
    fr_ours_cov = _mget("table7_real_radish_fr079", "本文方法（C²-Explore）", "cov", ".2f")
    fr_ours_auc = _mget("table7_real_radish_fr079", "本文方法（C²-Explore）", "auc", ".2f")
    fr_auct_cov = _mget("table7_real_radish_fr079", "Auction", "cov", ".2f")
    in_ours_cov = _mget("table7_real_radish_intel", "本文方法（C²-Explore）", "cov", ".2f")
    in_ours_auc = _mget("table7_real_radish_intel", "本文方法（C²-Explore）", "auc", ".2f")
    in_coex_cov = _mget("table7_real_radish_intel", "CoExplore-Rank", "cov", ".2f")
    in_rrt_cov = _mget("table7_real_radish_intel", "RRT-Assigner", "cov", ".2f")
    in_hr_cov = _mget("table7_real_radish_intel", "Hungarian-Rule", "cov", ".2f")
    in_cu_cov = _mget("table7_real_radish_intel", "Cost-Utility", "cov", ".2f")
    in_auct_cov = _mget("table7_real_radish_intel", "Auction", "cov", ".2f")
    mit_ours_cov = _mget("table7_real_radish_mit", "本文方法（C²-Explore）", "cov", ".2f")
    mit_ours_path = _mget("table7_real_radish_mit", "本文方法（C²-Explore）", "path", ".1f")
    mit_hr_cov = _mget("table7_real_radish_mit", "Hungarian-Rule", "cov", ".2f")
    mit_hr_path = _mget("table7_real_radish_mit", "Hungarian-Rule", "path", ".1f")

    sec47_md, sec47_html = prose_block(
        "4.7 公开真实机器人 SLAM 静态地图与外部仿真 ROS Bag 零样本闭环仿真验证",
        [
            "为保证外部完全可复现性并检验单一冻结模型在真实机器人 2D 激光 SLAM 建图噪声结构与超大尺度建筑几何下的跨尺度泛化能力，我们在三张公开真实机器人 2D 激光 SLAM 静态占据栅格地图以及一份外部仿真三维激光 ROS1 Bag 构建的静态地图上开展了多机零样本闭环仿真评测（需明确说明：本节均为基于静态地图的闭环多机仿真评测，而非真实物理机器人硬件在环实验）。",
            f"<b>基于三大公开真实机器人 2D 激光 SLAM 静态地图的 9 算法闭环仿真对比（表 7 与图 11）：</b>我们采用机器人领域广泛引用的 Radish / AIS Freiburg 公开真实机器人 2D 激光 SLAM 静态地图套件（由波恩大学 IPB 发布的闭环优化二维占据栅格地图）：（1）<b>Freiburg Building 079（fr079）</b>（398.2 m²，弗赖堡大学长走廊与密集办公室，由 Pioneer 2DX 采集建图）；（2）<b>Intel Research Lab</b>（512.0 m²，西雅图英特尔研究院多房间环形办公楼，由 Pioneer 2DX + SICK LMS200 采集建图）；（3）<b>MIT CSAIL</b>（753.2 m²，麻省理工大型教学楼静态 2D SLAM 地图）。在完全相同的 30 步决策预算、零微调协议与严格配对的 3 机/5 机 × 3 组环境随机种子（每地图 6 回合/训练种子）下，我们将本文冻结模型（3 个独立训练随机种子）与 8 个外部基线（Greedy、MinPos、RRT-Assigner、Cost-Utility、Auction、Hungarian-Rule、CoExplore-Rank 与 PIPE）配对仿真评测。如<b>表 7</b> 与<b>图 11</b> 所示：在 <b>Freiburg Building 079</b> 静态地图上，C²-Explore 是全部 9 个算法中<b>唯一能够达成 95% 覆盖的方法</b>（Reach@95 达 <b>{fr_ours_r95}%</b>，其余 8 个基线均为 0.0%），其 90% 达成率（<b>{fr_ours_r90}%</b>）、终态覆盖率（<b>{fr_ours_cov}%</b>，高于次优 Auction 的 {fr_auct_cov}%）与覆盖 AUC（<b>{fr_ours_auc}</b>）均居全场第一；在 <b>Intel Research Lab</b>（512.0 m²）上，<code>CoExplore-Rank</code> 凭借强空间分散启发式取得最高终态覆盖率（<b>{in_coex_cov}%</b>），本文方法以 <b>{in_ours_cov}%</b> 终态覆盖与 <b>{in_ours_auc}</b> 覆盖 AUC 位列第二，优于 RRT-Assigner（{in_rrt_cov}%）、Hungarian-Rule（{in_hr_cov}%）、Cost-Utility（{in_cu_cov}%）与 Auction（{in_auct_cov}%）；在超大尺度的 <b>MIT CSAIL</b>（753.2 m²，30 步受限预算）上，本文方法与 Hungarian-Rule 分别取得 <b>{mit_ours_cov}%</b>（路径 {mit_ours_path} m）与 {mit_hr_cov}%（路径 {mit_hr_path} m）的终态覆盖率，处于同组第一梯队。",
            "<b>外部仿真三维激光 ROS1 Bag 静态地图闭环仿真验证（图 10）：</b>在 CMU AirLab 公开 <b>TartanAir 仿真数据集</b>（Unreal Engine 合成三维激光雷达点云打包为 ROS1 Bag，并非真实物理激光雷达）构建的工业厂房静态占据栅格地图（<code>TartanAir Factory, 95.8 m²</code>，0.10 m/格，含合成三维点云悬空与低矮障碍结构）上，直接零样本部署同一冻结模型完成 80 回合闭环仿真（全程零报错）：本文方法在 3 机与 5 机下均实现 <b>100% 达成 95% 覆盖</b>，且 5 机总探索路径最短（<b>109.7 m</b>，低于 Auction 的 117.6 m 与 Hungarian-Rule 的 112.8 m），验证了冻结模型在外部仿真三维激光点云建图格式上的零样本迁移稳定性。",
        ],
    )

    # Assemble full publication-grade Chinese Experiments Section (Markdown + HTML/PDF)
    final_md_parts = [
        "# 第 4 章  实验（Experiments）",
        "",
        sec41_md,
        fig_md["f0"],
        md_sections[0],  # 附表 0（核心指标定义与公式）
        sec42_md,
        tbl_md["t1"],
        fig_md["f1"], fig_md["f2"], fig_md["f3"], fig_md["f6"], fig_md["f7"], fig_md["f8"],
        sec43_md,
        tbl_md["t2"],
        sec44_md,
        tbl_md["t3"],
        fig_md["f4"], fig_md["f9"],
        sec45_md,
        tbl_md["t4"], tbl_md["t5"],
        fig_md["f5"],
        sec46_md,
        tbl_md["t6a"], tbl_md["t6b"],
        sec47_md,
        tbl_md["t7"],
        fig_md["f10"], fig_md["f11"],
    ]

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(final_md_parts))
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_sections))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    design_html = """
<section class="tbl-block design-page">
  <h1 style="font-size:14.5pt; text-align:center; margin:0 0 4pt 0;">多机协同探索实验设计、指标定义与最终三线表</h1>
  <p style="font-size:8.6pt; text-align:center; margin:0 0 8pt 0; color:#1D4ED8;">
    <b>开源代码：</b><a href="https://github.com/jiajuns/C-2_EXPLORE" style="color:#1D4ED8; text-decoration:none;">https://github.com/jiajuns/C-2_EXPLORE</a>
    &emsp;|&emsp;
    <b>冻结模型权重（Release v1.0.0）：</b><a href="https://github.com/jiajuns/C-2_EXPLORE/releases/tag/v1.0.0" style="color:#1D4ED8; text-decoration:none;">https://github.com/jiajuns/C-2_EXPLORE/releases/tag/v1.0.0</a>
  </p>
  <div class="design-intro">
    <p><b>1. 数据集划分与设计：</b>所有模型权重与视觉先验参数在 HM3D 训练集（45 个场景，共收集 2,855 个多机反事实决策样本）上训练；视觉风险映射参数与四类盲区触发阈值通过将 45 个训练场景均分为 3 组（每次 30 场微调分割模型、15 场未见预测，轮换三次）获得的无重叠未见预测拟合后冻结。评测覆盖 4 个未见数据集：<b>HM3D Dev-16</b>（16 场 × 10 组配对环境随机种子）、<b>MP3D</b>（90 场；69 场为预固定、与算法无关的含四类盲区足迹与视觉缓存子集）、<b>HM3D-val</b>（100 场；25 场预固定盲区子集）和 <b>HSSD</b>（168 场；103 场预固定盲区子集）。</p>
    <p><b>2. 统一物理与通信仿真协议：</b>全部方法在完全一致的协议下评测（<code>LITE_LIDAR_FIX=1</code>，<code>guohua_v3_frontier_navmesh</code>，30 步上限，融合覆盖率达 95% 提前终止，严格地图通信交付 + 实时资源信念，Hungarian 解码），并严格配对相同的环境随机种子与机器人初始位姿。四类激光盲区（透明玻璃、地面落差、悬空障碍、低矮障碍）由 3D 场景网格自动投影生成真值掩码作为物理裁判：驶入玻璃/悬空/低矮触发碰撞停机与罚时，驶入落差触发跌落永久失效。本文方法所有指标均在配对环境种子上额外跨 <b>3 个独立训练随机种子报告均值 ± 标准差</b>。</p>
  </div>
  <p class="paper-caption" style="margin-top:6pt;"><span class="tbl-num">实验设计总表</span>&emsp;各组实验的具体设计与核心验证目的</p>
  <table class="three-line metrics-tbl">
    <thead>
      <tr>
        <th class="left" style="width:18%;">实验 / 对应表号</th>
        <th class="left" style="width:41%;">具体实验设计</th>
        <th class="left" style="width:41%;">核心验证目的（为了证明什么）</th>
      </tr>
    </thead>
    <tbody>
      <tr><td class="left"><b>主实验一（表 1）</b><br>四类盲区主对比</td><td class="left">在 HM3D Dev-16（16 场 × 10 配对环境随机种子 × 3R/5R）真实盲区动力学下，对标 7 个纯激光外部算法（经典规划、图学习 NeuralCoMapping、多机 RL Owned-RL）及 2 个视觉感知对照（SegFormer 硬掩码、同配 SPCR 的 Hungarian-Rule 公平对照）。</td><td class="left">证明：① 本文方法在四类盲区下可同时大幅提升覆盖达成率并使碰撞停机/时间损失腰斩；② 即使把同一套 SPCR 记忆插件公平赋予规则基线，本文学习评分器仍显著领先，排除“只靠外挂提分”的质疑。</td></tr>
      <tr><td class="left"><b>主实验二（表 2）</b><br>跨数据集四类盲区零样本泛化</td><td class="left">将在 HM3D 训练集训好的评分器与视觉先验直接零样本迁移到预固定、与算法无关的 MP3D（69/90 场）、HM3D-val（25/100 场）、HSSD（103/168 场）含视觉缓存盲区子集（3R/5R，环境种子 s0），严格配对对比外部纯激光与视觉硬掩码基线。</td><td class="left">证明跨数据集零样本泛化能力（无需微调即可稳定降碰撞 48%–58% 并取得最高覆盖率），同时揭示朴素视觉硬掩码在跨数据集上因过度封堵门洞而导致 Reach@95 暴跌 10–23 pp 的根本缺陷。</td></tr>
      <tr><td class="left"><b>主实验三（表 3）</b><br>跨数据集标准无盲区非退化</td><td class="left">在无盲区标准协议下，于 MP3D（90 场）、HM3D-val（100 场）、HSSD（168 场）跨 <b>3/5/7/10 机</b>四档规模汇总评测，对标 12 个外部算法（含 Qwen3.5-9B 大语言模型规划器 LLM-CoNavGPT）；本文方法推理期关闭视觉输入。</td><td class="left">证明针对盲区安全的训练配方在常规无盲区场景下<b>未引起整体性能退化</b>：HM3D-val / HSSD 均居全场第一，MP3D 与最优规则基线 Hungarian-Rule 基本持平（Reach@95 71.02% vs. 71.67%，−0.65 pp），并在三大数据集上显著超越多机 RL 与 9B LLM 规划器。</td></tr>
      <tr><td class="left"><b>消融实验一（表 4）</b><br>核心架构重训消融</td><td class="left">分别移除 4 个核心训练组件（视觉风险头、反事实联合分支、四类物理后果头、联合对比损失），在相同 2,855 样本与 3-epoch 配方下各自独立重训 3 个训练随机种子（12 模型），以<b>带 SPCR / 纯评分器</b>双口径在 Dev-16 全量（16 场 × 10 环境种子）评测。</td><td class="left">通过双口径对照消除推理期记忆插件的遮蔽效应，定量隔离四个核心训练组件对覆盖率、探索速度与大团队强协同（5R）的独立净贡献。</td></tr>
      <tr><td class="left"><b>消融实验二（表 5）</b><br>SPCR 记忆与规划机制拆解</td><td class="left">固定同一套评分器权重（3 个独立训练随机种子），在 Dev-16 全量上依次对比无记忆、硬掩码二值封路、纯视觉先验 + 风险分级约束松弛（关闭在线扩散）、以及完整碰撞触发对象级扩散记忆，并附同配记忆的规则基线。</td><td class="left">清晰拆解推理期三层子机制的递进增益：揭示硬掩码为何伤覆盖，验证数据驱动先验+分级约束松弛如何兼顾安全与可达性，并量化在线对象级扩散带来的额外降碰撞与提覆盖收益。</td></tr>
      <tr><td class="left"><b>消融实验三（表 6a/6b）</b><br>预测头离线精度与校准</td><td class="left">在未见开发集（168 决策快照）上离线评测四个物理后果头的归一化误差（RMSE/σ）、MAE 与同行排序准确率，以及视觉风险头在各接触通道和四类机制上的 ROC-AUC 与期望校准误差（ECE）。</td><td class="left">证明评分器性能提升源于物理一致的后果预测与良好校准的风险概率估计（Softplus 门控将路径与玻璃 ECE 降低 3–4 倍），而非黑箱过拟合。</td></tr>
    </tbody>
  </table>
</section>
"""

    metrics_html = """
<section class="tbl-block metrics-page">
  <p class="paper-caption"><span class="tbl-num">附表 0</span>&emsp;论文核心评价指标定义与计算方式总览</p>
  <table class="three-line metrics-tbl">
    <thead>
      <tr>
        <th class="left" style="width:18%;">指标名称</th>
        <th class="left" style="width:9%;">类别</th>
        <th class="left" style="width:33%;">物理含义</th>
        <th class="left" style="width:40%;">计算公式 / 统计口径</th>
      </tr>
    </thead>
    <tbody>
      <tr><td class="left"><b>最终真实覆盖率 (Cov, % ↑)</b></td><td class="left">探索性能</td><td class="left">回合结束时全队真实传感器观测覆盖到的自由空间占比</td><td class="left">Cov<sub>T</sub> = |F<sub>known</sub>(T) ∩ F<sub>free</sub>| / |F<sub>free</sub>| × 100%（F<sub>free</sub> 为连通且无落差、无低矮障碍的可通行自由栅格）</td></tr>
      <tr><td class="left"><b>95%/90% 达成率 (Reach@θ, % ↑)</b></td><td class="left">探索性能</td><td class="left">30 步决策预算内真实覆盖率达到 95% 或 90% 的回合占比</td><td class="left">Reach@θ = (1/N) ∑<sub>i=1..N</sub> 𝕀(max<sub>t≤T</sub> Cov<sub>t</sub><sup>(i)</sup> ≥ θ) × 100%，θ ∈ {0.95, 0.90}</td></tr>
      <tr><td class="left"><b>覆盖曲线面积 (覆盖 AUC, pp ↑)</b></td><td class="left">探索性能</td><td class="left">覆盖率随环境物理时间增长的归一化曲线下面积，反映探索快慢与终态覆盖</td><td class="left">AUC = (100/τ<sub>end</sub>) ∑<sub>t=1..T<sub>end</sub></sub> [(Cov<sub>t−1</sub>+Cov<sub>t</sub>)/2]·(τ<sub>t</sub>−τ<sub>t−1</sub>)（τ<sub>t</sub> 为累计物理时间，梯形积分）</td></tr>
      <tr><td class="left"><b>总探索路径 (Path, m ↓)</b></td><td class="left">探索效率</td><td class="left">全队 R 台机器人在单回合内沿实际执行轨迹行驶的累计总弧长</td><td class="left">Path = ∑<sub>r=1..R</sub> ∑<sub>t=1..T<sub>end</sub></sub> L<sub>exec</sub>(r, t)（单步实际执行折线轨迹弧长之和，单位：米）</td></tr>
      <tr><td class="left"><b>目标切换次数 (Switches ↓)</b></td><td class="left">决策稳定</td><td class="left">相邻步新分配目标与原锁定目标距离超 1.5 m 的全队累计次数</td><td class="left">Switches = ∑<sub>r=1..R</sub> ∑<sub>t=1..T<sub>end</sub></sub> 𝕀(‖g<sub>r</sub>(t) − g<sub>r</sub>(t−1)‖<sub>2</sub> &gt; 1.5 m)</td></tr>
      <tr><td class="left"><b>碰撞停机次数 (ColStop ↓)</b></td><td class="left">盲区安全</td><td class="left">激光平面/切片建图漏检玻璃/悬空/低矮障碍导致物理碰撞停机重规划次数</td><td class="left">单回合全队真实碰撞停机总次数，跨所有评测回合取均值</td></tr>
      <tr><td class="left"><b>失效机器人数 (Disabled ↓)</b></td><td class="left">盲区安全</td><td class="left">驶入未避让地面落差（负障碍）跌落并永久丧失行动能力的机数</td><td class="left">单回合全队永久失效机器人总台数，跨所有评测回合取均值</td></tr>
      <tr><td class="left"><b>盲区时间损失 (TimeLost, s ↓)</b></td><td class="left">盲区安全</td><td class="left">因盲区碰撞停机、恢复罚时及卡停等待造成的全队累计时间损耗</td><td class="left">单回合全队盲区碰撞与停滞罚时总和（秒），跨所有评测回合取均值</td></tr>
      <tr><td class="left"><b>归一化误差 (RMSE/σ ↓) / MAE ↓</b></td><td class="left">后果预测</td><td class="left">物理后果头的无量纲归一化均方根误差（&lt;1 优于均值基线）与 MAE</td><td class="left">RMSE/σ = √[(1/M)∑(ŷ<sub>j</sub>−y<sub>j</sub>)<sup>2</sup>] / Std(y)；MAE = (1/M)∑|ŷ<sub>j</sub>−y<sub>j</sub>|</td></tr>
      <tr><td class="left"><b>排序准确率 (Rank, % ↑)</b></td><td class="left">后果预测</td><td class="left">同机器人有效候选前沿对中，预测大小顺序与真值一致的比例</td><td class="left">RankAcc = (1/|P|) ∑<sub>(j,k)∈P</sub> 𝕀((ŷ<sub>j</sub>−ŷ<sub>k</sub>)(y<sub>j</sub>−y<sub>k</sub>) &gt; 0) × 100%</td></tr>
      <tr><td class="left"><b>风险判别 (ROC-AUC ↑)</b></td><td class="left">风险评估</td><td class="left">视觉风险头给真实危险前沿对打分高于安全前沿对的概率</td><td class="left">标准二分类 ROC 曲线下面积（0.5 为随机猜测，1.0 为完美判别）</td></tr>
      <tr><td class="left"><b>期望校准误差 (ECE ↓)</b></td><td class="left">风险评估</td><td class="left">预测风险概率与真实发生频率的加权偏差，衡量概率可信度</td><td class="left">ECE = ∑<sub>b=1..B</sub> (|B<sub>b</sub>|/M) |acc(B<sub>b</sub>) − conf(B<sub>b</sub>)|（等宽分箱，越接近 0 越准）</td></tr>
    </tbody>
  </table>
  <p class="footnote">注：全部主实验与消融均在统一协议（<code>LITE_LIDAR_FIX=1</code>，30 步，严格地图通信交付，Hungarian 解码，95% 提前终止）及完全配对的环境随机种子与初始位姿下评测；本文方法（Ours）额外跨 3 个独立训练随机种子报告均值 ± 标准差；<code>↑</code> 表示越高越好，<code>↓</code> 表示越低越好，同组最优加粗，浅蓝底色标注本文方法。</p>
</section>
"""

    body_html = "\n".join([
        design_html,
        sec41_html,
        fig_html["f0"],
        metrics_html,
        sec42_html,
        tbl_html["t1"],
        fig_html["f1"], fig_html["f2"], fig_html["f3"], fig_html["f6"], fig_html["f7"], fig_html["f8"],
        sec43_html,
        tbl_html["t2"],
        sec44_html,
        tbl_html["t3"],
        fig_html["f4"], fig_html["f9"],
        sec45_html,
        tbl_html["t4"], tbl_html["t5"],
        fig_html["f5"],
        sec46_html,
        tbl_html["t6a"], tbl_html["t6b"],
        sec47_html,
        tbl_html["t7"],
        fig_html["f10"], fig_html["f11"],
    ])

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>C²-Explore 第 4 章实验（中文完整版：正文、三线表与插图）</title>
<style>
  @page {{
    size: A4 landscape;
    margin: 13mm 11mm 13mm 11mm;
  }}
  body {{
    font-family: "Times New Roman", "Noto Serif CJK SC", "Source Han Serif CN", "SimSun", serif;
    color: #000;
    font-size: 9.2pt;
    line-height: 1.4;
    margin: 0;
    padding: 0;
  }}
  .tbl-block {{
    margin-bottom: 18pt;
    page-break-inside: avoid;
  }}
  .design-page {{
    page-break-after: always;
  }}
  .design-intro p {{
    margin: 0 0 4pt 0;
    font-size: 8.4pt;
    text-align: justify;
    line-height: 1.42;
  }}
  .metrics-page {{
    page-break-after: always;
  }}
  .metrics-tbl td {{
    white-space: normal !important;
    line-height: 1.35;
    padding: 3.4pt 4.5pt !important;
  }}
  .paper-caption {{
    font-size: 10pt;
    font-weight: 700;
    text-align: center;
    margin: 0 0 5pt 0;
    letter-spacing: 0.2px;
  }}
  .tbl-num {{
    font-weight: 700;
  }}
  table.three-line {{
    width: 100%;
    border-collapse: collapse;
    border-top: 1.4pt solid #000;
    border-bottom: 1.4pt solid #000;
    font-size: 8.5pt;
  }}
  table.three-line thead {{
    display: table-header-group;
  }}
  table.three-line tbody.keep-group {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  table.three-line thead tr.super-row th.super-th {{
    border-bottom: 0.6pt solid #000;
    text-align: center;
    padding: 3.5pt 4pt 2.5pt 4pt;
    font-weight: 700;
    font-size: 8.5pt;
  }}
  table.three-line thead tr.super-row th.super-empty {{
    border-bottom: none;
  }}
  table.three-line thead tr:last-child th {{
    border-bottom: 0.8pt solid #000;
    padding: 3.5pt 4pt;
    font-weight: 700;
    white-space: nowrap;
  }}
  table.three-line td {{
    padding: 2.9pt 4pt;
    border: none;
    white-space: nowrap;
  }}
  table.three-line th.left, table.three-line td.left {{
    text-align: left;
  }}
  table.three-line th.num, table.three-line td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  tr.group-row td {{
    font-weight: 600;
    background: #f5f5f5;
    border-top: 0.55pt solid #777;
    border-bottom: 0.35pt solid #bbb;
    padding: 3pt 4pt;
    text-align: left;
  }}
  tr.group-row.first-group td {{
    border-top: none;
  }}
  tr.ours-row td {{
    background: #eff6ff;
  }}
  .pm {{
    font-size: 7.2pt;
    color: #333;
    margin-left: 1pt;
  }}
  .footnote {{
    font-size: 8pt;
    color: #222;
    margin: 3.5pt 0 0 0;
    text-align: justify;
    line-height: 1.35;
  }}
  .fig-block {{
    page-break-before: always;
    page-break-inside: avoid;
    text-align: center;
    padding-top: 4pt;
  }}
  .fig-caption {{
    font-size: 9.8pt;
    font-weight: 700;
    text-align: center;
    margin: 7pt 0 2pt 0;
  }}
  .prose-sec {{
    margin: 10pt 0 12pt 0;
    page-break-inside: avoid;
  }}
  .sec-h2 {{
    font-size: 11.5pt;
    font-weight: 700;
    color: #111827;
    border-bottom: 0.9pt solid #374151;
    padding-bottom: 2.5pt;
    margin: 12pt 0 6pt 0;
  }}
  .body-p {{
    font-size: 9.2pt;
    line-height: 1.52;
    text-align: justify;
    text-indent: 2em;
    margin: 0 0 5pt 0;
    color: #111;
  }}
  code {{
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 8.2pt;
    background: #f3f4f6;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_doc)

    print("WROTE:", OUT_MD)
    print("WROTE:", OUT_TEX)
    print("WROTE:", OUT_HTML)
    print("WROTE:", OUT_JSON)


if __name__ == "__main__":
    main()
