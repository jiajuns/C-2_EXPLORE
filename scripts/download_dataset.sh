#!/usr/bin/env bash
# ==============================================================================
# C2-Explore One-Click Processed Dataset Downloader (Hugging Face Hub)
# Repository: https://huggingface.co/datasets/sunjiajun1/C2-Explore-Data
#
# Usage:
#   bash scripts/download_dataset.sh              # Default: --eval (~10 MB, 358 test maps + footprints + 13 cross-domain maps)
#   bash scripts/download_dataset.sh --eval       # Evaluation maps, 4-class footprints, split lists & baseline checkpoints (~35 MB)
#   bash scripts/download_dataset.sh --all        # Everything including 3,909 counterfactual training snapshots & 818 HM3D maps (~850 MB)
#   bash scripts/download_dataset.sh --dest ./datasets --all
#   bash scripts/download_dataset.sh --hf-mirror  # Use https://hf-mirror.com if direct HF access is slow
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_REPO="sunjiajun1/C2-Explore-Data"
DEST="${REPO_ROOT}/datasets"
MODE="eval"
USE_MIRROR=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval) MODE="eval"; shift ;;
    --all) MODE="all"; shift ;;
    --dest) DEST="$2"; shift 2 ;;
    --hf-mirror) USE_MIRROR=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ "$USE_MIRROR" -eq 1 ]]; then
  export HF_ENDPOINT="https://hf-mirror.com"
fi

# Resolve Python with huggingface_hub (or curl fallback)
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY="${REPO_ROOT}/.venv/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PY="${CONDA_PREFIX}/bin/python"
else
  PY="$(command -v python3)"
fi

mkdir -p "$DEST"

echo "=========================================================================="
echo " C2-Explore Dataset Downloader | mode=${MODE} | dest=${DEST}"
echo " Source: https://huggingface.co/datasets/${HF_REPO}"
echo "=========================================================================="

ALLOW_PATTERNS=(
  "README.md"
  "SHA256SUMS.txt"
  "configs/*"
  "splits/*"
  "data/eval_maps_358_hm3dval_mp3d_hssd.tar.gz"
  "data/obstacle_footprints_4class.tar.gz"
  "data/cross_domain_public_maps_13.tar.gz"
  "data/baseline_checkpoints.tar.gz"
)
if [[ "$MODE" == "all" ]]; then
  ALLOW_PATTERNS+=(
    "data/counterfactual_train_3909.tar.gz"
    "data/train_dev_maps_hm3d_818.tar.gz"
  )
fi

"$PY" - "$HF_REPO" "$DEST" "${ALLOW_PATTERNS[@]}" <<'PY'
import sys, urllib.request
from pathlib import Path

repo_id, dest = sys.argv[1], Path(sys.argv[2])
patterns = sys.argv[3:]

try:
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest),
        allow_patterns=patterns,
    )
    print("[OK] Downloaded via huggingface_hub.")
except ImportError:
    print("[INFO] huggingface_hub not found; install via 'pip install huggingface_hub' for fastest resumeable download.")
    raise SystemExit(1)
PY

echo "[*] Extracting archives into ${DEST}..."
for arc in \
  "${DEST}/data/eval_maps_358_hm3dval_mp3d_hssd.tar.gz" \
  "${DEST}/data/obstacle_footprints_4class.tar.gz" \
  "${DEST}/data/cross_domain_public_maps_13.tar.gz" \
  "${DEST}/data/baseline_checkpoints.tar.gz" \
  "${DEST}/data/counterfactual_train_3909.tar.gz" \
  "${DEST}/data/train_dev_maps_hm3d_818.tar.gz"
do
  if [[ -f "$arc" ]]; then
    echo "    extracting $(basename "$arc")..."
    tar -xzf "$arc" -C "$DEST"
  fi
done

echo "[*] Verifying SHA-256 checksums for downloaded files..."
(
  cd "$DEST"
  python3 - <<'PY'
import hashlib
from pathlib import Path

checked = 0
for line in Path("SHA256SUMS.txt").read_text().splitlines():
    if not line.strip():
        continue
    want, rel = line.split(None, 1)
    p = Path(rel.strip())
    if not p.exists():
        continue
    h = hashlib.sha256()
    with p.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got != want:
        raise SystemExit(f"[FAIL] SHA-256 mismatch for {rel}: got {got}, want {want}")
    checked += 1
print(f"[OK] Verified {checked} downloaded files against SHA256SUMS.txt.")
PY
)

echo ""
echo "[DONE] Dataset ready under: ${DEST}"
echo "  - 358 external test maps : ${DEST}/eval_maps_358/{hm3d_val,mp3d,hssd}"
echo "  - 4-class footprints     : ${DEST}/obstacle_footprints_4class/{hm3d_val,mp3d,hssd,train45_dev16}"
echo "  - 13 cross-domain maps   : ${DEST}/cross_domain_public_maps/{native,res_010}"
echo "  - Split manifests        : ${DEST}/splits/"
if [[ "$MODE" == "all" ]]; then
  echo "  - 3,909 train snapshots  : ${DEST}/counterfactual_train_3909/"
  echo "  - 818 HM3D train/dev maps: ${DEST}/train_dev_maps_hm3d/"
fi
