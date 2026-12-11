#!/usr/bin/env bash
set -u
P1_CKPT=$1
B=${RUN_ROOT:-/data/e1b_work/c2_trackB_v4_runs}
C=${CODE_DIR:-/data/e1b_work/c2_trackB_v4_code}
TB=$C/trackB_pipeline
mkdir -p "$B/lists_p2" "$B/runs_phase2"
cd "$B"
MAXW=${MAXW:-48}; MAXLOAD=${MAXLOAD:-60}; P="$B/phase2.progress"
PY=/data/e1b_work/scale/venv_cu/bin/python
mine(){ pgrep -fc "collect_one_step_teacher_dataset[.]py --run-dir $B/runs_phase2"; }
N=$($PY -c "import json; print(len(json.load(open('$TB/jobs_phase2_120scenes.json'))))")
echo "$(date -u +%FT%TZ) phase2 start (commit=$(git -C $C rev-parse --short HEAD)): $N jobs, MAXW=$MAXW MAXLOAD=$MAXLOAD order=LPT_desc_R ckpt=$P1_CKPT" >> "$P"
# Longest-Processing-Time (LPT) dispatch order: R=7 -> 5 -> 3 (preserves exact shard IDs & seeds)
ORDER=$($PY -c "
import json
js = json.load(open('$TB/jobs_phase2_120scenes.json'))
order = sorted(range(len(js)), key=lambda idx: (-int(js[idx]['R']), int(js[idx]['shard'])))
print(' '.join(str(x) for x in order))
")
for i in $ORDER; do
  read MODE R SH LAT LOSS NEP <<< $($PY -c "
import json
j = json.load(open('$TB/jobs_phase2_120scenes.json'))[$i]
open('$B/lists_p2/job$i.txt', 'w').write(''.join(s + '\n' for s in j['scenes']))
print(j['mode'], j['R'], j['shard'], j['comm_lat_ms'], j['comm_loss_pct'], len(j['scenes']))
")
  while [ $(mine) -ge $MAXW ] || [ $(cut -d" " -f1 /proc/loadavg | cut -d. -f1) -ge $MAXLOAD ] || [ $(awk "/MemAvailable/{print \$2}" /proc/meminfo) -lt 40000000 ]; do sleep 20; done
  CODE_DIR="$C" setsid nohup "$TB/collect_shard_v13_phase2.sh" "$MODE" "$R" "$SH" "$LAT" "$LOSS" "$B/lists_p2/job$i.txt" "$B/runs_phase2" "$NEP" "$P1_CKPT" > /dev/null 2>&1 < /dev/null &
  echo "$(date -u +%FT%TZ) p2 job $i mode=$MODE R=$R comm=${LOSS}%/${LAT}ms shard=$SH eps=$NEP launched (mine=$(mine))" >> "$P"
  sleep 2
done
while [ $(mine) -gt 0 ]; do sleep 30; done
if ! $PY "$TB/verify_collection_stage.py" --stage phase2 --jobs-json "$TB/jobs_phase2_120scenes.json" --runs-dir "$B/runs_phase2" >> "$P" 2>&1; then
  echo "$(date -u +%FT%TZ) ERROR: PHASE2 VERIFICATION FAILED — refusing to write PHASE2_DONE!" >> "$P"
  exit 1
fi
echo "$(date -u +%FT%TZ) PHASE2 DONE (VERIFIED): $(find $B/runs_phase2 -name '*.pt' | wc -l) samples" >> "$P"
touch "$B/PHASE2_DONE"
