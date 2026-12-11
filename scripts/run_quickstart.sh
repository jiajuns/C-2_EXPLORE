#!/usr/bin/env bash
# ==============================================================================
# C2-Explore One-Click Quickstart & Reproduction Launcher
# ==============================================================================
# Automatically downloads frozen v2.0.0 weights (with SHA-256 verification) and
# runs closed-loop multi-robot exploration with identical initial poses.
#
# Quickstart (no external 3D datasets required, runs in ~30-60s):
#   bash scripts/run_quickstart.sh                     # 3 robots on 3 bundled public maps (Ours vs Hungarian-Rule)
#   bash scripts/run_quickstart.sh --robots 5          # 5 robots on bundled public maps
#   bash scripts/run_quickstart.sh --robots 10         # 10-robot zero-shot scaling demo (trained only on R <= 8)
#   bash scripts/run_quickstart.sh --seed-model 2      # Use frozen seed 2 checkpoint
#   bash scripts/run_quickstart.sh --device cpu        # Force CPU execution
#
# Full Live Online RGB-D Mode (requires --mode full Habitat-Sim + 3D GLB + footprints):
#   bash scripts/run_quickstart.sh --mode online_rgbd \
#     --scene-list configs/test_mp3d_panel.txt \
#     --scene-glb-root /path/to/mp3d_raw \
#     --footprints-dir /path/to/bs_assets/mp3d/footprints \
#     --robots 3 --seed 0 --max-scenes 3
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="lite"
ROBOTS=3
ENV_SEED=0
MODEL_SEED=1
MAX_STEPS=30
DEVICE="auto"
OUT_DIR="${REPO_ROOT}/demo_outputs"
SCENE_LIST=""
SCENE_GLB_ROOT=""
FOOTPRINTS_DIR=""
MAX_SCENES=""
SKIP_BASELINE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --robots) ROBOTS="$2"; shift 2 ;;
    --seed) ENV_SEED="$2"; shift 2 ;;
    --seed-model) MODEL_SEED="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --scene-list) SCENE_LIST="$2"; shift 2 ;;
    --scene-glb-root) SCENE_GLB_ROOT="$2"; shift 2 ;;
    --footprints-dir) FOOTPRINTS_DIR="$2"; shift 2 ;;
    --max-scenes) MAX_SCENES="$2"; shift 2 ;;
    --skip-baseline) SKIP_BASELINE=1; shift ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# 1. Resolve Python interpreter
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY="${REPO_ROOT}/.venv/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PY="${CONDA_PREFIX}/bin/python"
else
  PY="$(command -v python3)"
fi

# 2. Auto-resolve compute device
if [[ "$DEVICE" == "auto" ]]; then
  DEVICE="$("$PY" -c 'import torch; print("cuda:0" if torch.cuda.is_available() else "cpu")')"
fi

# 3. Ensure frozen weights are present & SHA-256 verified
CKPT="${REPO_ROOT}/checkpoints/c2_explore_v13_s${MODEL_SEED}_best.pt"
SEG_BASE="${REPO_ROOT}/checkpoints/segformer_b0_ade512_base"
SEG_FT="${REPO_ROOT}/checkpoints/segformer_b0_ft_indoor16"
ONT_JSON="${SEG_FT}/icfm_indoor16_exact_label_v1.json"
VRC_JSON="${REPO_ROOT}/configs/champion_visual_runtime_contract.json"
if [[ ! -f "$CKPT" || ! -d "$SEG_BASE" || ! -d "$SEG_FT" ]]; then
  if [[ "$MODEL_SEED" == "1" ]]; then
    bash "${REPO_ROOT}/scripts/download_weights.sh"
  else
    bash "${REPO_ROOT}/scripts/download_weights.sh" --all
  fi
fi

# 4. Frozen v7.14 inference environment contract
export PYTHONPATH="${REPO_ROOT}/graph_scorer:${REPO_ROOT}/simulation_habitat/python"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0
export LITE_LIDAR_FIX=1
export LITE_POCKET_FRONTIER_FEATURES=1
export LITE_V11_FAST=1
export BLIND_SPOT_COVREF_BIGCOMP=1
export GRAPH_SCORER_ASTAR_CACHE=1
export GRAPH_SCORER_ASTAR_NUMBA="${GRAPH_SCORER_ASTAR_NUMBA:-1}"
export V13_DEBIAS_LOCKED_SHORTCUT=1
export V13_NODE_POSE_CONF_FEAT=1
export V13_NEURAL_GEODESIC_BELIEF=1
export V13_CAMERA_FIELD=camera_mech_pair
export V12_CAMERA_MISSING_POLICY=zero

mkdir -p "$OUT_DIR"

echo "=========================================================================="
echo " C2-Explore Quickstart | mode=${MODE} | robots=${ROBOTS} | device=${DEVICE}"
echo " Checkpoint: ${CKPT}"
echo "=========================================================================="

if [[ "$MODE" == "lite" ]]; then
  PANEL_FILE="${OUT_DIR}/demo_panel.txt"
  cat > "$PANEL_FILE" <<EOF
${REPO_ROOT}/demo_maps/tartanair_factory/map.yaml
${REPO_ROOT}/demo_maps/fr079/map.yaml
${REPO_ROOT}/demo_maps/intel/map.yaml
EOF

  OURS_DIR="${OUT_DIR}/ours_s${MODEL_SEED}_${ROBOTS}r_s${ENV_SEED}"
  RULE_DIR="${OUT_DIR}/hungarian_rule_${ROBOTS}r_s${ENV_SEED}"
  mkdir -p "$OURS_DIR" "$RULE_DIR"

  echo "[1/2] Running C2-Explore (frozen v13-Coupled s${MODEL_SEED}, camera_kept=False, ${ROBOTS}R)..."
  "$PY" "${REPO_ROOT}/graph_scorer/scripts/evaluate_rollout_behavior.py" \
    --scorer model \
    --model-path "$CKPT" \
    --device "$DEVICE" \
    --scene-list "$PANEL_FILE" \
    --robots "$ROBOTS" \
    --seed "$ENV_SEED" \
    --max-steps "$MAX_STEPS" \
    --stop-at-fused-coverage 0.95 \
    --realism-profile guohua_v3_frontier_navmesh \
    --simulate-comm-delivery \
    --strict-map-delivery \
    --live-resource-belief \
    --target-match-tolerance-m 1.5 \
    --forward-frontier-mask valid \
    --spatial-completion-intervention camera_off \
    --segformer-checkpoint "$SEG_BASE" \
    --visual-ontology-json "$ONT_JSON" \
    --visual-runtime-contract "$VRC_JSON" \
    --segformer-device cpu \
    --strict-const-hysteresis \
    --switch-penalty-mode const \
    --switch-penalty-const 0.15 \
    --switch-penalty-alpha 1.0 \
    --episode-output-dir "$OURS_DIR" \
    --output "${OURS_DIR}/summary.json"

  if [[ "$SKIP_BASELINE" -eq 0 ]]; then
    echo "[2/2] Running Hungarian-Rule baseline (matched initial poses, ${ROBOTS}R)..."
    "$PY" "${REPO_ROOT}/graph_scorer/scripts/evaluate_rollout_behavior.py" \
      --scorer hungarian_rule \
      --device cpu \
      --scene-list "$PANEL_FILE" \
      --robots "$ROBOTS" \
      --seed "$ENV_SEED" \
      --max-steps "$MAX_STEPS" \
      --stop-at-fused-coverage 0.95 \
      --realism-profile guohua_v3_frontier_navmesh \
      --simulate-comm-delivery \
      --strict-map-delivery \
      --live-resource-belief \
      --target-match-tolerance-m 1.5 \
      --forward-frontier-mask valid \
      --episode-output-dir "$RULE_DIR" \
      --output "${RULE_DIR}/summary.json"
  fi

  "$PY" - "$OURS_DIR" "$RULE_DIR" "$SKIP_BASELINE" <<'PY'
import glob, json, sys
from pathlib import Path

ours_dir, rule_dir, skip_base = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
names = ["tartanair_factory", "fr079 (Real SLAM)", "intel (Real SLAM)"]
ours_eps = [json.loads(p.read_text()) for p in sorted(ours_dir.glob("episode_*.json"))]
rule_eps = [json.loads(p.read_text()) for p in sorted(rule_dir.glob("episode_*.json"))] if not skip_base else []

print("\n===================== Quickstart Closed-Loop Results =====================")
print(f"{'Scene':<20} | {'Method':<16} | {'R95':>4} | {'Cov(%)':>7} | {'Path(m)':>8} | {'Switch':>6} | {'PoseOK':>6}")
print("-" * 82)
for i, o in enumerate(ours_eps):
    sc = names[i] if i < len(names) else f"scene_{i}"
    r = rule_eps[i] if i < len(rule_eps) else None
    pose_ok = "1:1" if (r and o.get("initial_pose_sha256") == r.get("initial_pose_sha256")) else "-"
    print(f"{sc:<20} | {'C2-Explore':<16} | {('YES' if o.get('reached_95') else 'no'):>4} | {o.get('true_coverage',0)*100:7.2f} | {o.get('path_length_m',0):8.2f} | {int(o.get('switches', o.get('switch_count', 0))):6d} | {pose_ok:>6}")
    if r:
        print(f"{'':<20} | {'Hungarian-Rule':<16} | {('YES' if r.get('reached_95') else 'no'):>4} | {r.get('true_coverage',0)*100:7.2f} | {r.get('path_length_m',0):8.2f} | {int(r.get('switches', r.get('switch_count', 0))):6d} | {pose_ok:>6}")
print("=" * 82)
print(f"Full episode JSONs saved under: {ours_dir.parent}")
PY

elif [[ "$MODE" == "online_rgbd" ]]; then
  if [[ -z "$SCENE_LIST" || -z "$SCENE_GLB_ROOT" || -z "$FOOTPRINTS_DIR" ]]; then
    echo "[ERROR] --mode online_rgbd requires --scene-list, --scene-glb-root, and --footprints-dir." >&2
    exit 1
  fi
  export BLIND_SPOT_CAMERA_FEATURES=1
  export BLIND_SPOT_CAMERA_RANGE_M=4.0
  export V13_BRAKE_MODE=learned_clean_revocable
  export V13_AUTO_REVOKE_AFTER=2
  export V13_BAYES_INTERVENTION=1
  export V13_CAUSAL_LOOKAHEAD=1
  export V13_LOOKAHEAD_KEEP_WEIGHT=0.0
  export V13_LOOKAHEAD_DAMPING_BETA=0.35

  RGBD_DIR="${OUT_DIR}/online_rgbd_s${MODEL_SEED}_${ROBOTS}r_s${ENV_SEED}"
  mkdir -p "$RGBD_DIR"
  EXTRA_ARGS=()
  if [[ -n "$MAX_SCENES" ]]; then
    EXTRA_ARGS+=(--max-scenes "$MAX_SCENES")
  fi

  "$PY" "${REPO_ROOT}/graph_scorer/scripts/evaluate_rollout_behavior.py" \
    --scorer model \
    --model-path "$CKPT" \
    --device "$DEVICE" \
    --scene-list "$SCENE_LIST" \
    --robots "$ROBOTS" \
    --seed "$ENV_SEED" \
    --max-steps "$MAX_STEPS" \
    --stop-at-fused-coverage 0.95 \
    --realism-profile guohua_v3_frontier_navmesh \
    --simulate-comm-delivery \
    --strict-map-delivery \
    --live-resource-belief \
    --target-match-tolerance-m 1.5 \
    --forward-frontier-mask valid \
    --lidar-blind-spots glass,drop,overhang,low \
    --blind-spot-footprints-dir "$FOOTPRINTS_DIR" \
    --blind-spot-camera-range-m 4.0 \
    --hazard-dynamics realistic \
    --hazard-drop-mode disable \
    --hazard-collision-stop-s 5.0 \
    --hazard-drop-stop-s 60.0 \
    --hazard-backoff-m 0.3 \
    --vision-blind-spot-correction learned_soft_v2 \
    --strict-online-rgbd \
    --scene-glb-root "$SCENE_GLB_ROOT" \
    --online-segformer-checkpoint "${REPO_ROOT}/checkpoints/segformer_b0_ft_indoor16" \
    --online-visual-ontology-json "${REPO_ROOT}/checkpoints/segformer_b0_ft_indoor16/icfm_indoor16_exact_label_v1.json" \
    --online-vision-device "$DEVICE" \
    --visual-gpu-device-id 0 \
    --spatial-completion-intervention camera_off \
    --segformer-checkpoint "$SEG_BASE" \
    --visual-ontology-json "$ONT_JSON" \
    --visual-runtime-contract "$VRC_JSON" \
    --segformer-device cpu \
    --strict-const-hysteresis \
    --switch-penalty-mode const \
    --switch-penalty-const 0.15 \
    --switch-penalty-alpha 1.0 \
    --episode-output-dir "$RGBD_DIR" \
    --output "${RGBD_DIR}/summary.json" \
    "${EXTRA_ARGS[@]}"
  echo "[DONE] Online RGB-D evaluation saved to ${RGBD_DIR}"
else
  echo "[ERROR] Unknown --mode '${MODE}'. Choose 'lite' or 'online_rgbd'." >&2
  exit 1
fi
