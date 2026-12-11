#!/usr/bin/env bash
set -u
MODE=$1; R=$2; I=$3; LAT=$4; LOSS=$5; L=$6; OUT=$7; NEP=$8; P1_CKPT=$9
W=/data/e1b_work; C=${CODE_DIR:-$W/c2_trackB_v4_code}; PY=$W/scale/venv_cu/bin/python; V=$W/scale/v12d
export PYTHONPATH="$C/graph_scorer:$C/simulation_habitat/python" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LITE_POCKET_FRONTIER_FEATURES=1 LITE_V11_FAST=1 LITE_LIDAR_FIX=1
export MAP_ONLY_BELIEF=1 EXEC_CAMERA_OFF=1 BR_SIDECAR=1 BR_HORIZON=8 BR_PASSES=2
export BR_OUTCOME_TARGETS=1 BR_OUTCOME_OWN_LEG=1 BR_HAZARD_PENALTY=0.005
export COLLECT_SLIM_V11=1 VIS_V1_DRIVER=v13_causal_p1
export V13_BRAKE_MODE=learned_clean_revocable V13_AUTO_REVOKE_AFTER=2
export V13_BAYES_INTERVENTION=1 V13_ALLOC_GEODESIC=1 V13_ALLOC_GEODESIC_DS=2
export V13_CAUSAL_LOOKAHEAD=1 V13_LOOKAHEAD_KEEP_WEIGHT=0.0 V13_LOOKAHEAD_DAMPING_BETA=0.35
export V13_NODE_POSE_CONF_FEAT=1 V13_NEURAL_GEODESIC_BELIEF=1 V13_CAMERA_FIELD=camera_mech_pair
if [ "$MODE" = "blindspot" ]; then
  export BLIND_SPOT_FOOTPRINTS_DIR=$V/footprints4 BLIND_SPOT_KINDS=all
  export BLIND_SPOT_CAMERA_FEATURES=1 BLIND_SPOT_CAMERA_RANGE_M=4.0 BLIND_SPOT_COVREF_BIGCOMP=1
  export BLIND_SPOT_HAZARD_DYNAMICS=realistic BLIND_SPOT_DROP_MODE=disable
  export BLIND_SPOT_COLLISION_STOP_S=5 BLIND_SPOT_BACKOFF_M=0.3
  export BLIND_SPOT_SEGCACHE_FT=$V/segcache_ft_oof BLIND_SPOT_SEGCACHE_B0=""
  export BLIND_SPOT_CORRECTION=none BLIND_SPOT_RISK_MEMORY=learned_soft_v2
  export V13_REQUIRE_GEODESIC_BELIEF=1
  export V12_CAMERA_MISSING_POLICY=error
else
  # Extra 75 zero-overlap buildings from 640-pool: clean LiDAR topology + camera-zero mode (for Table 2/3 MP3D/HSSD)
  export BLIND_SPOT_CAMERA_FEATURES=0
  export BLIND_SPOT_CORRECTION=none BLIND_SPOT_RISK_MEMORY=none
  export V13_REQUIRE_GEODESIC_BELIEF=0
  export V12_CAMERA_MISSING_POLICY=zero
  unset BLIND_SPOT_FOOTPRINTS_DIR BLIND_SPOT_KINDS BLIND_SPOT_SEGCACHE_FT BLIND_SPOT_SEGCACHE_B0 || true
fi
COMM_ARGS=()
if [ "$LOSS" -gt 0 ]; then
  COMM_ARGS=(--comm-fixed-latency-ms "$LAT" --comm-fixed-packet-loss-percent "$LOSS")
fi
run=$OUT/p2_${MODE}_r${R}_c${LOSS}_shard_${I}; mkdir -p $run
rm -f "$run/exit_code.txt"
git -C "$C" rev-parse HEAD > "$run/git_commit.txt" 2>/dev/null || true
env | grep -E "^(BR_|BLIND_SPOT|MAP_ONLY|EXEC_|COLLECT_|VIS_V1|LITE_|V12_|V13_)" | sort > $run/collect_env.txt
nice -n 19 $PY $C/graph_scorer/scripts/collect_one_step_teacher_dataset.py \
  --run-dir $run --output-dir $run/samples --samples 100000 --scene-list $L \
  --scene-sampling sequential --samples-per-scene 1 --operational-stop-after-episodes $NEP \
  --seed $((181000 + 100*R + I)) --robots $R --workers 1 --episode-steps 6 \
  --execute-repeat 5 --label-execute-repeat 5 --top-k 3 --random-k 1 --candidate-ranking utility \
  --random-start --forbid-sample-overwrite --branch-others-policy locked --track-a-keep-switch \
  --inject-locked-target-candidate --travel-overhead-sidecar --communication-k-step-sidecar --communication-k-steps 5 \
  --simulate-comm-delivery --live-resource-belief --strict-map-delivery "${COMM_ARGS[@]}" \
  --execute-policy model --execute-model-path "$P1_CKPT" --execute-model-fail-closed \
  --execute-switch-penalty-alpha 1.0 --execute-switch-penalty-mode const --execute-switch-penalty-const 0.15 \
  --teacher-scoring-mode utility --teacher-gain-key target_local_unknown_to_known_gain --teacher-norm-mode per_row \
  --realism-profile guohua_v3_frontier_navmesh --rollout-mode fixed_astar_distance --rollout-distance-m 1 \
  --switch-match-tolerance-m 1.5 --target-switch-replan-distance-m 1 --vision-mode none --visual-world-belief \
  --segformer-checkpoint $W/frozen_artifacts/segformer-b0-finetuned-ade-512-512/489d5cd81a0b59fab9b7ea758d3548ebe99677da \
  --visual-ontology-json $W/frozen_artifacts/visual_ontology/icfm_indoor16_exact_label_v1.json --segformer-device cpu \
  --consequence-geometry-features --gain-path-visibility-features --gain-path-patch-features \
  > $run/shard.log 2>&1
RC=$?
echo "$RC" > "$run/exit_code.txt"
exit "$RC"
