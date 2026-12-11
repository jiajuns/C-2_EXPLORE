#!/usr/bin/env bash
# ==============================================================================
# C2-Explore One-Click Environment Setup Script
# ==============================================================================
# Usage:
#   bash scripts/setup_env.sh                  # Lite mode (.venv: PyTorch + PyG + Numba, runs frozen inference & demo maps)
#   bash scripts/setup_env.sh --mode full      # Full mode (conda/mamba: adds habitat-sim=0.3.3 headless for live online RGB-D)
#   bash scripts/setup_env.sh --cuda cpu       # Force CPU-only PyTorch wheels
#   bash scripts/setup_env.sh --cn-mirror      # Use Tsinghua PyPI / conda mirrors
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="lite"
CUDA_TAG="auto"
ENV_NAME="c2_explore"
VENV_DIR="${REPO_ROOT}/.venv"
CN_MIRROR=0
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --cuda) CUDA_TAG="$2"; shift 2 ;;
    --env-name) ENV_NAME="$2"; shift 2 ;;
    --venv-dir) VENV_DIR="$2"; shift 2 ;;
    --cn-mirror) CN_MIRROR=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

detect_cuda_tag() {
  if [[ "$CUDA_TAG" != "auto" ]]; then
    echo "$CUDA_TAG"
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local drv_cuda
    drv_cuda="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]\+\)\.\([0-9]\+\).*/\1.\2/p' | head -n 1 || true)"
    if [[ -n "$drv_cuda" ]]; then
      local maj="${drv_cuda%%.*}"
      local min="${drv_cuda#*.}"
      if (( maj > 12 || (maj == 12 && min >= 8) )); then
        echo "cu128"
        return
      elif (( maj == 12 && min >= 4 )); then
        echo "cu124"
        return
      elif (( maj == 12 )); then
        echo "cu121"
        return
      elif (( maj == 11 )); then
        echo "cu118"
        return
      fi
    fi
    echo "cu124"
  else
    echo "cpu"
  fi
}

RESOLVED_CUDA="$(detect_cuda_tag)"
PIP_EXTRA_ARGS=()
if [[ "$CN_MIRROR" -eq 1 ]]; then
  PIP_EXTRA_ARGS+=(-i "https://pypi.tuna.tsinghua.edu.cn/simple")
fi

install_python_deps() {
  local py="$1"
  echo "[setup_env] Upgrading pip/setuptools/wheel..."
  "$py" -m pip install --upgrade pip setuptools wheel "${PIP_EXTRA_ARGS[@]}"

  echo "[setup_env] Installing PyTorch (${RESOLVED_CUDA})..."
  if [[ "$RESOLVED_CUDA" == "cpu" ]]; then
    "$py" -m pip install "torch>=2.3,<2.8" torchvision --index-url https://download.pytorch.org/whl/cpu
  else
    "$py" -m pip install "torch>=2.3,<2.8" torchvision --index-url "https://download.pytorch.org/whl/${RESOLVED_CUDA}"
  fi

  echo "[setup_env] Installing PyTorch Geometric, Transformers, SciPy, Numba, and simulator dependencies..."
  "$py" -m pip install "${PIP_EXTRA_ARGS[@]}" \
    "torch-geometric>=2.5,<2.8" \
    "transformers>=4.44,<5.0" \
    "numpy>=1.24,<2.0" \
    "scipy>=1.11,<1.15" \
    "PyYAML>=6.0" \
    "imageio>=2.31" \
    "opencv-python-headless>=4.8" \
    "matplotlib>=3.7" \
    "numba>=0.59" \
    "pytest>=7.4" \
    "tqdm"

  echo "[setup_env] Installing local simulation_habitat package (editable)..."
  "$py" -m pip install --no-build-isolation --no-deps -e "${REPO_ROOT}/simulation_habitat"

  # Optional C fast A* library build
  if command -v gcc >/dev/null 2>&1 && [[ -f "${REPO_ROOT}/simulation_habitat/python/st_entrygraph_lite/fast_astar.c" ]]; then
    echo "[setup_env] Compiling libfast_astar.so..."
    gcc -O3 -shared -fPIC \
      "${REPO_ROOT}/simulation_habitat/python/st_entrygraph_lite/fast_astar.c" \
      -o "${REPO_ROOT}/simulation_habitat/python/st_entrygraph_lite/libfast_astar.so" -lm || true
  fi
}

verify_install() {
  local py="$1"
  local expect_habitat="$2"
  echo "[setup_env] Verifying installed environment..."
  PYTHONPATH="${REPO_ROOT}/graph_scorer:${REPO_ROOT}/simulation_habitat/python" \
    "$py" - <<PY
import torch, torch_geometric, transformers, scipy, numpy, yaml
import graph_scorer, simulation_habitat, st_entrygraph_lite
print(f"OK | torch={torch.__version__} (cuda={torch.cuda.is_available()}) pyg={torch_geometric.__version__} transformers={transformers.__version__} numpy={numpy.__version__}")
if "${expect_habitat}" == "1":
    import habitat_sim
    print(f"OK | habitat_sim={habitat_sim.__version__}")
PY
  echo "[setup_env] Running quick unit verification (debias + fast planner)..."
  PYTHONPATH="${REPO_ROOT}/graph_scorer:${REPO_ROOT}/simulation_habitat/python" \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    "$py" -m pytest -q \
      "${REPO_ROOT}/graph_scorer/tests/test_v13_debias_locked_shortcut.py" \
      "${REPO_ROOT}/graph_scorer/tests/test_grid_planner_fast.py"
}

echo "=================================================================="
echo " C2-Explore Environment Setup | mode=${MODE} | cuda=${RESOLVED_CUDA}"
echo "=================================================================="

if [[ "$MODE" == "lite" ]]; then
  echo "[setup_env] Creating Python virtual environment at ${VENV_DIR}..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  install_python_deps "${VENV_DIR}/bin/python"
  verify_install "${VENV_DIR}/bin/python" 0
  echo ""
  echo "[DONE] Lite environment ready!"
  echo "  Activate:   source ${VENV_DIR}/bin/activate"
  echo "  Quickstart: bash scripts/run_quickstart.sh"

elif [[ "$MODE" == "full" ]]; then
  CONDA_CMD=""
  if command -v mamba >/dev/null 2>&1; then
    CONDA_CMD="mamba"
  elif command -v conda >/dev/null 2>&1; then
    CONDA_CMD="conda"
  else
    cat >&2 <<'ERR'
[ERROR] --mode full requires conda or mamba to install habitat-sim=0.3.3 (headless EGL).
Install Miniforge in 1 minute, then re-run:
  curl -fsSL https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -o /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  bash scripts/setup_env.sh --mode full
ERR
    exit 1
  fi

  CONDA_BASE="$(conda info --base)"
  # shellcheck disable=SC1091
  source "${CONDA_BASE}/etc/profile.d/conda.sh"

  if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[setup_env] Creating conda environment '${ENV_NAME}' with Python 3.10 + habitat-sim=0.3.3 (headless)..."
    "$CONDA_CMD" create -y -n "${ENV_NAME}" \
      -c aihabitat -c conda-forge \
      python=3.10 cmake=3.26 habitat-sim=0.3.3 headless
  else
    echo "[setup_env] Reusing existing conda environment '${ENV_NAME}'..."
    "$CONDA_CMD" install -y -n "${ENV_NAME}" \
      -c aihabitat -c conda-forge \
      habitat-sim=0.3.3 headless
  fi

  CONDA_PY="${CONDA_BASE}/envs/${ENV_NAME}/bin/python"
  install_python_deps "$CONDA_PY"
  verify_install "$CONDA_PY" 1
  echo ""
  echo "[DONE] Full Habitat-Sim environment ready!"
  echo "  Activate:   conda activate ${ENV_NAME}"
  echo "  Quickstart: bash scripts/run_quickstart.sh"
else
  echo "[ERROR] Unknown --mode '${MODE}'. Choose 'lite' or 'full'." >&2
  exit 1
fi
