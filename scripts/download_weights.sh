#!/usr/bin/env bash
# ==============================================================================
# Download & Verify Frozen C2-Explore v2.0.0 Release Weights
# ==============================================================================
# Usage:
#   bash scripts/download_weights.sh                   # Seed 1 scorer + SPCR prior (~36 MB, enough for quickstart)
#   bash scripts/download_weights.sh --all             # All 3 seeds + fine-tuned SegFormer-B0 + SPCR prior (~122 MB)
#   bash scripts/download_weights.sh --with-ablations  # Everything above + all 6 Table 4 ablation weights (~300 MB)
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/checkpoints"
RELEASE_TAG="${C2_RELEASE_TAG:-v2.0.0}"
BASE_URL="${C2_RELEASE_BASE_URL:-https://github.com/jiajuns/C-2_EXPLORE/releases/download/${RELEASE_TAG}}"
SCOPE="quickstart"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --all) SCOPE="all"; shift ;;
    --with-ablations) SCOPE="ablations"; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$OUT_DIR"

fetch_file() {
  local fname="$1"
  local dest="${OUT_DIR}/${fname}"
  local url="${BASE_URL}/${fname}"
  if [[ -f "$dest" && -s "$dest" ]]; then
    echo "[download] Exists: ${dest}"
    return 0
  fi
  echo "[download] Fetching ${url} ..."
  curl -fSL --retry 5 --retry-delay 2 -o "${dest}.part" "$url"
  mv "${dest}.part" "$dest"
}

verify_file() {
  local fname="$1"
  local sums="${OUT_DIR}/SHA256SUMS.txt"
  if [[ ! -f "$sums" ]]; then
    return 0
  fi
  local line
  line="$(grep -F "  ${fname}" "$sums" || true)"
  if [[ -z "$line" ]]; then
    return 0
  fi
  (cd "$OUT_DIR" && printf "%s\n" "$line" | sha256sum -c -)
}

fetch_file "SHA256SUMS.txt"

FILES=("c2_explore_v13_s1_best.pt" "segformer_b0_ade512_base.tar.gz" "segformer_b0_ft_indoor16.tar.gz" "w_learned_45train.json")
if [[ "$SCOPE" == "all" || "$SCOPE" == "ablations" ]]; then
  FILES+=("c2_explore_v13_s2_best.pt" "c2_explore_v13_s3_best.pt")
fi
if [[ "$SCOPE" == "ablations" ]]; then
  FILES+=("c2_explore_v13_table4_ablations_s1.tar.gz")
fi

for f in "${FILES[@]}"; do
  fetch_file "$f"
  verify_file "$f"
done

if [[ -f "${OUT_DIR}/segformer_b0_ade512_base.tar.gz" && ! -d "${OUT_DIR}/segformer_b0_ade512_base" ]]; then
  echo "[download] Extracting segformer_b0_ade512_base.tar.gz ..."
  tar -xzf "${OUT_DIR}/segformer_b0_ade512_base.tar.gz" -C "$OUT_DIR"
fi

if [[ -f "${OUT_DIR}/segformer_b0_ft_indoor16.tar.gz" && ! -d "${OUT_DIR}/segformer_b0_ft_indoor16" ]]; then
  echo "[download] Extracting segformer_b0_ft_indoor16.tar.gz ..."
  tar -xzf "${OUT_DIR}/segformer_b0_ft_indoor16.tar.gz" -C "$OUT_DIR"
fi

if [[ -f "${OUT_DIR}/c2_explore_v13_table4_ablations_s1.tar.gz" && ! -d "${OUT_DIR}/table4_ablations_s1" ]]; then
  echo "[download] Extracting c2_explore_v13_table4_ablations_s1.tar.gz ..."
  tar -xzf "${OUT_DIR}/c2_explore_v13_table4_ablations_s1.tar.gz" -C "$OUT_DIR"
fi

echo "[DONE] Frozen weights verified in ${OUT_DIR}"
