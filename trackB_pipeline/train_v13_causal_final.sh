#!/usr/bin/env bash
set -euo pipefail
DEV=${1:-cuda:0}
SEED=${2:-1}
RUN=${3:-v13_causal_scratch_s1}
W=/data/e1b_work
B=${RUN_ROOT:-$W/c2_trackB_v4_runs}
C=${CODE_DIR:-$W/c2_trackB_v4_code}
TB=$C/trackB_pipeline
PY=$W/scale/venv_cu/bin/python
OUT=$B/train/$RUN
DS=${DS_OVERRIDE:-$B/ds_final_mix_75_25}
mkdir -p "$OUT" "$DS"
cp "$TB/cfg_v13_scratch_s1.yaml" "$OUT/cfg.yaml"
$PY -c "
import yaml
p = '$OUT/cfg.yaml'
c = yaml.safe_load(open(p))
c['training_stage'] = 'v13_causal_scratch_final_120scenes_coupled_v73'
ot = c['offline_training']
ot['epochs'] = 15
ot['lr'] = 4e-4
ot['optimizer_type'] = 'adamw'
ot['no_weight_decay_1d_and_norm'] = True
ot['gradient_accumulation_steps'] = 4
ot['grad_clip_norm'] = 2.0
ot['lr_schedule'] = 'cosine'
ot['lr_warmup_epochs'] = 0.5
ot['lr_min_ratio'] = 0.05
ot['optimizer_lr_multipliers'] = {'camera_evidence_v12.hazard_weight_raw': 7.5}
ot['seed'] = int($SEED)
ot.pop('init_checkpoint', None)
m = c['model']
m['coupled_encoder_enabled'] = True
m['pair_grid_refiner']['attn_res'] = True
m['pair_grid_refiner']['spatial_bias'] = True
m['head_decision_layer_enabled'] = True
m['head_decision_layer'] = {'width': 64, 'heads': 4, 'base_loops': 3, 'max_loops': 8, 'include_hazard': False, 'detach_consequences': True, 'attn_res': True, 'spatial_bias': True}
hz = m['camera_evidence_v12']['hazard_head']
hz['detach_score_mid'] = False
hz['detach_hazard_cost_in_score'] = True
hz['pos_weight'] = [1.43, 1.0, 4.0, 3.63]
hz['prior_pos_rates'] = [0.327, 0.874, 0.0325, 0.0707]
prefixes = list(c['offline_training'].get('allow_new_head_prefixes', []))
if 'head_decision_layer.' not in prefixes:
    prefixes.append('head_decision_layer.')
c['offline_training']['allow_new_head_prefixes'] = prefixes
yaml.safe_dump(c, open(p, 'w'), sort_keys=False)
"
git -C "$C" rev-parse HEAD > "$OUT/git_commit.txt"
export PYTHONPATH="$C/graph_scorer:$C/simulation_habitat/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export V13_CAMERA_FIELD=camera_mech_pair
export BR_TEACHER=1 BR_FIELD_PREFIX=br BR_CONTRAST_W=0.5 BR_ANCHOR_W=off BR_GAIN_MIN=0.0 BR_SCORE_SCALE=4.0 DUAL_RL_W=0
export TEACHER_DATASET_CACHE=1 TEACHER_SLIM_CACHE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export V12_CAMERA_DROPOUT=0.30 V12_SYNTH_ZERO_CAMERA=1 V13_NODE_POSE_CONF_FEAT=1
export V13_SINKHORN_DEEP_SUP=0.05
export V13_FIXED_VAL_SCENES_FILE="$TB/fixed_val24_scenes.txt"
export V13_REQUIRE_FIXED_VAL_MIN_SCENES=24
export V13_FORBID_VAL_OVERLAP_FILES="$TB/dev16_panel.txt:$TB/test_hm3dval_panel.txt"
exec $PY -u "$C/graph_scorer/scripts/train_with_teacher.py" \
  --dataset-dir "$DS" --config "$OUT/cfg.yaml" --device "$DEV" --save "$OUT/model.pt" --run-name "$RUN" \
  > "$OUT/train.log" 2>&1
