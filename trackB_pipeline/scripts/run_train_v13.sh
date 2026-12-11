#!/usr/bin/env bash
# v13 training (code_v13): run_train_v12.sh with the v13 tree and switches.  usage: run_train_v13.sh DATA RUN CFG
set -u
ulimit -n 1048576
S=/data/e1b_work/scale
DATA=$1; RUN=$2; CFG=$3; shift 3
export PYTHONPATH="$S/code_v13/graph_scorer:$S/code_v13/simulation_habitat/python" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export BR_TEACHER=1 BR_FIELD_PREFIX=br DUAL_RL_W=0 BR_SCORE_SCALE=4.0 BR_ANCHOR_W=0.3 BR_GAIN_MIN=0.0 BR_CONTRAST_W=0.5 BR_UNEVAL_ANCHOR=1
export TEACHER_DATASET_CACHE=1 TEACHER_SLIM_CACHE=1 V12_CAMERA_DROPOUT=0.3 V12_SYNTH_ZERO_CAMERA=0
export V13_CAMERA_FIELD=camera_mech_pair V13_FREEZE_DEAD_CCSH=1
INIT=${INIT:-$S/br/champion_pg_init.pt}; DEV=${DEV:-cuda:0}
[ -f $DATA/DATA_V12_READY ] || { echo "refusing: $DATA/DATA_V12_READY missing"; exit 2; }
mkdir -p $S/train/$RUN
env | grep -E "^(BR_|DUAL_|TEACHER_|V12_|V13_)" | sort > $S/train/$RUN/teacher_env.txt
{ echo "[run_train_v13] $(date -u +%FT%TZ) run=$RUN data=$DATA ($(ls $DATA | grep -c '\.pt$') pt) cfg=$CFG init=$INIT dev=$DEV"; sed 's/^/[run_train_v13] env /' $S/train/$RUN/teacher_env.txt; } > $S/train/$RUN/train.log
exec nice -n 19 $S/venv_cu/bin/python $S/code_v13/graph_scorer/scripts/train_with_teacher.py \
  --dataset-dir $DATA --config $CFG --device $DEV --init-from $INIT --save $S/train/$RUN/model.pt --run-name $RUN "$@" >> $S/train/$RUN/train.log 2>&1
