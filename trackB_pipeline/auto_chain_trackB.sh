#!/usr/bin/env bash
set -u
B=${RUN_ROOT:-/data/e1b_work/c2_trackB_v4_runs}
C=${CODE_DIR:-/data/e1b_work/c2_trackB_v4_code}
TB=$C/trackB_pipeline
PY=/data/e1b_work/scale/venv_cu/bin/python
mkdir -p "$B"
LOG="$B/auto_chain.log"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

GIT_SHA=$(git -C "$C" rev-parse HEAD)
GIT_DIRTY=$(git -C "$C" status --short)
log "=== auto_chain_trackB v5 started: commit=$GIT_SHA dirty=${GIT_DIRTY:-CLEAN} ==="
if [ -n "$GIT_DIRTY" ]; then
  log "ERROR: Dirty git working tree at $C! Refusing to run."
  exit 1
fi

stage_to_shm() {
  local src_dir=$1
  local tag=$2
  local shm_dir="/dev/shm/c2_trackB_${tag}_$$"
  local avail_kb=$(df -k /dev/shm | awk 'NR==2{print $4}')
  if [ "${avail_kb:-0}" -ge 40000000 ]; then
    rm -rf "$shm_dir"
    mkdir -p "$shm_dir"
    cp -L "$src_dir"/*.pt "$shm_dir/" 2>/dev/null || { rm -rf "$shm_dir"; echo "$src_dir"; return; }
    echo "$shm_dir"
  else
    echo "$src_dir"
  fi
}

if [ ! -f "$B/PHASE1_DONE" ]; then
  log "Stage B0 starting: fresh Phase 1 pure hungarian_rule collection on clean v4 checkout"
  RUN_ROOT="$B" CODE_DIR="$C" "$TB/dispatch_phase1.sh"
fi
if [ ! -f "$B/PHASE1_DONE" ]; then
  log "ERROR: PHASE1_DONE missing! Stopping chain."
  exit 1
fi

mkdir -p "$B/ds_phase1_pure"
rm -f "$B/ds_phase1_pure"/*.pt
for f in "$B"/runs_train/hungarian_*_shard_*/samples/*.pt; do
  [ -f "$f" ] || continue
  sh=$(basename "$(dirname "$(dirname "$f")")")
  bn=$(basename "$f")
  ln -sf "$f" "$B/ds_phase1_pure/${sh}__${bn}"
done
ls "$B/ds_phase1_pure"/*.pt | sort > "$B/phase1_samples_manifest.txt"
N_P1=$(wc -l < "$B/phase1_samples_manifest.txt")
log "ds_phase1_pure linked: $N_P1 pure hungarian_rule samples"

SHM_P1=$(stage_to_shm "$B/ds_phase1_pure" "p1")
log "Stage B1 dataset staged at $SHM_P1 (single-seed v13_causal_p1_s1 on cuda:0)"
DS_OVERRIDE="$SHM_P1" RUN_ROOT="$B" CODE_DIR="$C" "$TB/train_v13_causal_p1.sh" cuda:0 101 v13_causal_p1_s1 &
PID1=$!
log "Launched Stage B1 v13_causal_p1_s1(cuda:0, pid=$PID1)"
wait $PID1; RC1=$?
if [ "$SHM_P1" != "$B/ds_phase1_pure" ]; then rm -rf "$SHM_P1"; fi
log "v13_causal_p1_s1 finished: rc1=$RC1"
if [ "$RC1" -ne 0 ]; then
  log "ERROR: Stage B1 v13_causal_p1_s1 failed (rc1=$RC1)! Stopping chain."
  exit 1
fi

P1_CKPT="$C/graph_scorer/models/v13_causal_p1_s1/model_best.pt"
if [ ! -f "$P1_CKPT" ]; then P1_CKPT="$B/train/v13_causal_p1_s1/model.pt"; fi
if [ ! -f "$P1_CKPT" ]; then log "ERROR: v13_causal_p1 checkpoint missing!"; exit 1; fi
P1_SHA=$(sha256sum "$P1_CKPT" | awk '{print $1}')
log "Stage B2 starting: 120-scene pure self-bootstrapped Phase 2 driven ONLY by $P1_CKPT (sha256=$P1_SHA)"
RUN_ROOT="$B" CODE_DIR="$C" "$TB/dispatch_phase2_120scenes.sh" "$P1_CKPT"
if [ ! -f "$B/PHASE2_DONE" ]; then log "ERROR: PHASE2_DONE missing!"; exit 1; fi

mkdir -p "$B/ds_final_mix_75_25"
rm -f "$B/ds_final_mix_75_25"/*.pt
GIT_SHA=$(git -C "$C" rev-parse HEAD)
$PY - "$B" "$C" "$GIT_SHA" "$P1_CKPT" "$P1_SHA" <<'PYEOF' >> "$LOG" 2>&1
import glob, hashlib, json, os, random, sys
from pathlib import Path
B, C, git_sha, p1_ckpt, p1_sha = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
p2 = sorted(glob.glob(str(B / "runs_phase2/*/samples/*.pt")))
p1 = sorted(glob.glob(str(B / "runs_train/hungarian_*_shard_*/samples/*.pt")))
rng = random.Random(20261208)
n_p1_target = min(len(p1), max(1, len(p2) // 3))
p1_sel = sorted(rng.sample(p1, n_p1_target)) if len(p1) > n_p1_target else p1
ds = B / "ds_final_mix_75_25"
mix_names = []
for tag, items in (("p2", p2), ("p1", p1_sel)):
    for f in items:
        sh = Path(f).parent.parent.name
        bn = Path(f).name
        name = f"{tag}__{sh}__{bn}"
        os.symlink(f, ds / name)
        mix_names.append(name)
(B / "phase2_samples_manifest.txt").write_text("\n".join(p2) + "\n")
(B / "final_mix_samples_manifest.txt").write_text("\n".join(mix_names) + "\n")
val24 = (C / "trackB_pipeline/fixed_val24_scenes.txt").read_bytes()
prov = {
    "git_commit_sha": git_sha,
    "git_dirty": False,
    "init_checkpoint": None,
    "p1_driver_ckpt": p1_ckpt,
    "p1_driver_sha256": p1_sha,
    "fixed_val24_sha256": hashlib.sha256(val24).hexdigest(),
    "n_phase1_total": len(p1),
    "n_phase2_total": len(p2),
    "n_mix_p1_selected": len(p1_sel),
    "n_mix_total": len(mix_names),
    "actual_p2_fraction": round(len(p2) / max(1, len(mix_names)), 4),
}
(B / "trackB_audit_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
print("PROVENANCE_WRITTEN:", json.dumps(prov))
PYEOF

SHM_B3=$(stage_to_shm "$B/ds_final_mix_75_25" "b3")
log "Stage B3 starting: SINGLE-BATCH 6-process dual-GPU (cuda:0=coupled s1/s2/s3, cuda:1=legacy s1/s2/s3, no MPS for exact per-PID VRAM, ds=$SHM_B3)"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 DS_OVERRIDE="$SHM_B3" RUN_ROOT="$B" CODE_DIR="$C" "$TB/train_v13_causal_final.sh" cuda:0 1 v13_causal_scratch_s1 &
FP1=$!; sleep 3
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 DS_OVERRIDE="$SHM_B3" RUN_ROOT="$B" CODE_DIR="$C" "$TB/train_v13_causal_final.sh" cuda:0 2 v13_causal_scratch_s2 &
FP2=$!; sleep 3
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 DS_OVERRIDE="$SHM_B3" RUN_ROOT="$B" CODE_DIR="$C" "$TB/train_v13_causal_final.sh" cuda:0 3 v13_causal_scratch_s3 &
FP3=$!; sleep 3
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 DS_OVERRIDE="$SHM_B3" RUN_ROOT="$B" CODE_DIR="$C" "$TB/train_v13_legacy_ablation.sh" cuda:1 1 v13_legacy_arch_ablation_s1 &
LP1=$!; sleep 3
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 DS_OVERRIDE="$SHM_B3" RUN_ROOT="$B" CODE_DIR="$C" "$TB/train_v13_legacy_ablation.sh" cuda:1 2 v13_legacy_arch_ablation_s2 &
LP2=$!; sleep 3
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 DS_OVERRIDE="$SHM_B3" RUN_ROOT="$B" CODE_DIR="$C" "$TB/train_v13_legacy_ablation.sh" cuda:1 3 v13_legacy_arch_ablation_s3 &
LP3=$!
log "Stage B3 launched 6 concurrent PIDs: coupled=$FP1/$FP2/$FP3 legacy=$LP1/$LP2/$LP3"
wait $FP1; FRC1=$?
wait $FP2; FRC2=$?
wait $FP3; FRC3=$?
wait $LP1; LRC1=$?
wait $LP2; LRC2=$?
wait $LP3; LRC3=$?
if [ "$SHM_B3" != "$B/ds_final_mix_75_25" ]; then rm -rf "$SHM_B3"; fi
if [ "$FRC1" -ne 0 ] || [ "$FRC2" -ne 0 ] || [ "$FRC3" -ne 0 ] || [ "$LRC1" -ne 0 ] || [ "$LRC2" -ne 0 ] || [ "$LRC3" -ne 0 ]; then
  log "ERROR: Stage B3 failed (coupled=$FRC1/$FRC2/$FRC3, legacy=$LRC1/$LRC2/$LRC3)! Refusing to write TRACKB_ALL_DONE."
  exit 1
fi
log "=== ALL TRACK B + PAIRED LEGACY ABLATION COMPLETE (coupled=$FRC1/$FRC2/$FRC3, legacy=$LRC1/$LRC2/$LRC3) ==="
touch "$B/TRACKB_ALL_DONE"
