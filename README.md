# C²-Explore: Counterfactual Consequence-Conditioned Multi-Robot Collaborative Exploration

Official frozen codebase (**`v2.0.0` / `v13-coupled-freeze-v7.14`**), from-scratch counterfactual training pipeline (`Track B`, 120 zero-overlap buildings), online RGB-D traversability memory (`SPCR`), and audited evaluation suite for **C²-Explore**.

> ### [Release v2.0.0 Weights & Videos](https://github.com/jiajuns/C-2_EXPLORE/releases/tag/v2.0.0) | [Freeze Manifest](./configs/C2_EXPLORE_MODEL_FREEZE_MANIFEST_v714.json) | [Audited Results](./results/README.md)

---

## System Overview

<p align="center">
  <img src="./assets/figA_system_architecture.png" width="100%" alt="C2-Explore System Architecture"/>
</p>

In indoor multi-robot exploration, LiDAR-based occupancy maps—whether produced by 2D planar scanners or 3D LiDARs (such as Livox Mid-360) projected into navigable maps—systematically omit four classes of geometric and optical obstacles: **transparent glass** (near-infrared laser transmission), **floor drop-offs / descending stairs** (grazing-angle occlusion and missing returns), **overhanging structures** (cantilevered tabletops/cabinets above the scan band), and **low ground obstacles** (thresholds/bases beneath the lower FoV cutoff). Conversely, directly converting noisy RGB-D semantic segmentation into binary hard obstacle masks blocks doorways and narrow corridors. Multi-robot teams also operate under delayed and lossy inter-robot communication.

**C²-Explore (`v13-Coupled`, `3.57 M` parameters)** addresses these challenges through three coupled components:

1. **Counterfactual Consequence-Conditioned Assignment Scorer (`graph_scorer/model/`)**:
   - Trained offline from a **2-Pass Best-Response counterfactual simulator teacher** (3,909 snapshots = 3,120 train / 789 fixed scene-grouped validation across 120 `HM3D-train` buildings, team sizes $R \le 8$, single-stage 15-epoch training).
   - **Coupled Heterogeneous Graph Encoder (`encoder.py`)** + **Team-Size-Agnostic Looped `PairGridRefiner` (`pair_grid_refiner.py`)** with row/column axial attention, depth-wise attention residuals (AttnRes), and iterative differentiable Log-Sinkhorn claim passing.
   - **Four Physical Outcome Heads** (`coverage_gain`, `travel_cost_residual`, `comm_residual`, `physical_switch`) + a **4-channel analytically debiased obstacle-contact head** (`HazardHead`), separated by explicit gradient isolation (`detach`) and fused in Stage-2 (`ConsequenceConditionedScoreHead` + `HeadDecisionLayer`) before exact masked Hungarian matching (`switch_penalty=0.15`, locked-target shortcut indicators zeroed at inference).
2. **Online RGB-D Bidirectional Traversability Memory (`SPCR`) & Causal Lookahead (`simulation_habitat/python/st_entrygraph_lite/`)**:
   - Real-time onboard RGB-D rendering (`SegFormer-B0` fine-tuned on `HM3D-train45`, zero offline disk cache) projected into local BEV cells with a frozen 3-fold OOF `12 × 4` visual prior (`configs/w_learned_45train.json`).
   - Online team-shared Bayesian updates increase cell traversal cost around physical collision events (and transfer across rooms via 10-D feature signatures) while revoking false-positive visual stops upon confirmed collision-free traversal (strictly preserving confirmed drop-off cells).
3. **Strict Zero-Leakage, Pose-Matched Evaluation (`53,476` Audited Episodes)**:
   - Covers **358 held-out buildings** (`MP3D` 90, `HM3D-val` 100, `HSSD` 168), including **205 buildings** with all four LiDAR-omitted obstacle classes evaluated under 100% live online RGB-D rendering (`online_disk_segcache_reads=0`, `online_frames_rendered>0`), plus **12 public real-SLAM / ROS 2 / warehouse static maps**, **`12R / 15R / 20R` extreme scaling**, and **85% IR/ToF glass depth dropout**.

<p align="center">
  <img src="./assets/figC_qualitative_rollouts.png" width="100%" alt="Qualitative Rollouts Comparison"/>
</p>

---

## Frozen Checkpoints & Release Assets (`v2.0.0`)

Download all frozen weights from [GitHub Release `v2.0.0`](https://github.com/jiajuns/C-2_EXPLORE/releases/tag/v2.0.0) and verify with `sha256sum -c SHA256SUMS.txt`:

| Asset | Purpose | SHA-256 (first 16 hex) |
| :--- | :--- | :--- |
| `c2_explore_v13_s1_best.pt` | Primary frozen scorer (seed 1, best ep 6, val pair acc `45.80%`) | `01b2ad13621c73c0` |
| `c2_explore_v13_s2_best.pt` | Primary frozen scorer (seed 2, best ep 9, val pair acc `46.31%`) | `9e4ebe7f406240e8` |
| `c2_explore_v13_s3_best.pt` | Primary frozen scorer (seed 3, best ep 9, val pair acc `46.39%`) | `38d28f9cc2761d97` |
| `segformer_b0_ft_indoor16.tar.gz` | Fine-tuned SegFormer-B0 (`HM3D-train45`) + ontology JSON | see `SHA256SUMS.txt` |
| `w_learned_45train.json` | Frozen 3-fold OOF `12 × 4` visual prior & brake threshold | `f1ac2f8c328a89cf` |
| `c2_explore_v13_table4_ablations_s1.tar.gz` | All 6 scratch-retrained Table 4 ablation checkpoints (`s1`) | see `SHA256SUMS.txt` |
| `C2_Explore_RAL_Supplementary.mp4` | Closed-loop online RGB-D multi-robot exploration demo | see `SHA256SUMS.txt` |
| `C2_Explore_RealSLAM_CrossDomain_Demo.mp4` | Cross-domain real-robot SLAM & factory static-map demo | see `SHA256SUMS.txt` |

---

## Key Audited Results

### Table 1: 205 Held-Out 3D Buildings with Four LiDAR-Omitted Obstacle Classes (100% Live Online RGB-D, 615 Episodes / Method / Team Size)

| Method (6 Algorithmic Paradigms) | 3R R95 (%)↑ | 3R Cov (%)↑ | 3R Path (m)↓ | 3R CStop↓ | 5R R95 (%)↑ | 5R Cov (%)↑ | 5R Path (m)↓ | 5R CStop↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cost-Utility (LiDAR-only) | 25.69 | 79.89 | 109.79 | 16.24 | 44.07 | 84.30 | 134.31 | 20.84 |
| Auction (LiDAR-only) | 25.20 | 79.87 | 109.44 | 15.93 | 41.63 | 84.49 | 135.92 | 21.25 |
| RRT-Assigner (LiDAR-only) | 26.50 | 79.47 | 86.82 | 16.88 | 43.09 | 84.24 | 110.42 | 21.82 |
| CoExplore-Rank (LiDAR-only) | 23.74 | 75.03 | 107.31 | 16.43 | 39.84 | 82.03 | 131.20 | 21.49 |
| Hungarian-Rule (LiDAR-only) | 28.62 | 81.18 | 108.93 | 15.31 | 45.37 | 84.81 | 137.61 | 20.84 |
| NeuralCoMapping (GNN, LiDAR-only) | 19.35 | 72.13 | 86.53 | 17.97 | 30.24 | 78.29 | 117.10 | 24.51 |
| ST-GRL (MARL, LiDAR-only) | 26.34 | 76.87 | 96.47 | 16.29 | 40.16 | 82.89 | 113.07 | 22.74 |
| LLM-CoNavGPT (Qwen3.5-9B, LiDAR-only) | 14.15 | 66.05 | 98.25 | 18.61 | 26.99 | 73.54 | 128.97 | 24.61 |
| Hungarian-Rule + SegFormer (Hard Mask) | 30.08 | 80.87 | 108.57 | 14.08 | 44.39 | 84.47 | 137.25 | 18.60 |
| Hungarian-Rule + SPCR | 29.92 | 81.20 | 110.38 | 13.06 | 44.39 | 84.98 | 139.00 | 17.41 |
| Hungarian-Rule + SPCR + Lookahead | 32.52 | 81.23 | 106.76 | 13.27 | 44.55 | 85.75 | 129.98 | 17.96 |
| **C²-Explore (Ours, 3-seed)** | **33.66** | **81.66** | **83.44** | **13.28** | **47.15** | **85.95** | **104.74** | **17.39** |

### Scaling, Communication Stress, Zero-Shot Transfer & Runtime

- **358-Building Scaling (`camera_kept=False`, single frozen scorer trained on $R \le 8$)**: `#1` R95 at `3R / 5R / 7R / 10R` (`63.87% / 73.46% / 78.58% / 80.82%`); at **10R zero-shot**, `+8.19 pp` R95 (95% CI `[+5.87, +10.52]`) and `-15.4%` team path vs `NeuralCoMapping`.
- **Extreme Team-Size Extrapolation (`12R / 15R / 20R` = `1.5×–2.5×` training max)**: `-20.3% / -19.0% / -15.2%` shorter team path vs `Hungarian-Rule` and `+10.78–12.77 pp` higher coverage vs `NeuralCoMapping`.
- **Unseen OOD Communication Stress (`2000 ms + 80%` packet loss)**: `20.81%` R95 & `66.99 m` path vs `Rule + SPCR` (`17.89%`, `82.62 m`, `-18.9%` path).
- **Single-GPU Exclusive Runtime (`RTX PRO 6000`, Numba `A*`)**: **`157.4 ms` (3R, 6.4 Hz)** and **`197.0 ms` (5R, 5.1 Hz)** total online RGB-D algorithm time per macro decision step; **`178.6 ms` (5.6 Hz)** at 10R zero-shot.

<p align="center">
  <img src="./assets/figD_scaling_and_ood_comm.png" width="100%" alt="Scaling and OOD Communication Results"/>
</p>

<p align="center">
  <img src="./assets/figZ2_packB_extreme_scaling_20r.png" width="100%" alt="Extreme 12R-20R Scaling"/>
</p>

---

## Repository Structure

| Folder | Contents |
| :--- | :--- |
| `graph_scorer/` | Core collaborative scorer (`model/`), graph feature builders (`graph/`), counterfactual teacher & trainer (`teacher/`, `training/`), baselines (`inference/`), frozen scripts (`scripts/collect_one_step_teacher_dataset.py`, `train_with_teacher.py`, `evaluate_rollout_behavior.py`, `evaluate_prediction_heads.py`), and unit tests (`tests/`). |
| `simulation_habitat/` | Multi-robot simulator (`st_entrygraph_lite/env.py`), four-class LiDAR-omitted obstacle physics (`blind_spots.py`), live Habitat-Sim RGB-D projection (`online_rgbd_vision.py`), online SPCR memory (`ttt_semantic_memory.py`), delayed comm & lookahead adapter (`simulation_habitat/rl_explore_adapter.py`), wireless resource simulator (`resource_sim/`), and 51-test causal acceptance suite. |
| `trackB_pipeline/` | Pure from-scratch 120-building counterfactual data collection & training orchestration scripts. |
| `configs/` | Frozen `v7.14` manifest (`C2_EXPLORE_MODEL_FREEZE_MANIFEST_v714.json`), `w_learned_45train.json`, training YAML, and all train/val/test scene panels. |
| `scripts/` | Strict fail-closed table validator (`generate_paper_tables.py`), asset builders (`asset_builders/`), and `LLM-CoNavGPT` scorer (`llm_conavgpt/scorer.py`). |
| `results/` | Machine-readable audited metric summaries for all 53,476 closed-loop episodes and fine-grained timing benchmarks. |
| `assets/` | High-resolution architecture and benchmark figures. |

---

## Installation & Verification

```bash
# 1. Install simulation_habitat in editable mode
cd simulation_habitat && pip install -e . && cd ..

# 2. Export PYTHONPATH
export PYTHONPATH="$PWD/graph_scorer:$PWD/simulation_habitat/python"

# 3. Run the frozen causal, planner, debias & camera acceptance tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q \
  simulation_habitat/python/tests/test_stage1_causal_acceptance.py \
  graph_scorer/tests/test_grid_planner_fast.py \
  graph_scorer/tests/test_v13_debias_locked_shortcut.py \
  graph_scorer/tests/test_v12_camera_evidence.py
```

---

## Reproducing Frozen Evaluation & Training

### Zero-Shot Evaluation (Online RGB-D with Frozen `v13-Coupled` Weights)

```bash
export PYTHONPATH="$PWD/graph_scorer:$PWD/simulation_habitat/python"
export LITE_LIDAR_FIX=1 BLIND_SPOT_COVREF_BIGCOMP=1 PYTHONHASHSEED=0
export GRAPH_SCORER_ASTAR_CACHE=1 GRAPH_SCORER_ASTAR_NUMBA=0
export BLIND_SPOT_CAMERA_FEATURES=1 BLIND_SPOT_CAMERA_RANGE_M=4.0
export V13_BRAKE_MODE=learned_clean_revocable V13_AUTO_REVOKE_AFTER=2
export V13_BAYES_INTERVENTION=1 V13_CAUSAL_LOOKAHEAD=1
export V13_LOOKAHEAD_KEEP_WEIGHT=0.0 V13_LOOKAHEAD_DAMPING_BETA=0.35
export V13_NODE_POSE_CONF_FEAT=1 V13_NEURAL_GEODESIC_BELIEF=1
export V13_CAMERA_FIELD=camera_mech_pair V13_DEBIAS_LOCKED_SHORTCUT=1
export V12_CAMERA_MISSING_POLICY=zero

python3 graph_scorer/scripts/evaluate_rollout_behavior.py \
  --scorer model --device cuda:0 \
  --model-path checkpoints/c2_explore_v13_s1_best.pt \
  --scene-list configs/test_mp3d_panel.txt \
  --robots 3 --seed 0 --max-steps 30 --stop-at-fused-coverage 0.95 \
  --realism-profile guohua_v3_frontier_navmesh \
  --simulate-comm-delivery --strict-map-delivery --live-resource-belief \
  --lidar-blind-spots glass,drop,overhang,low \
  --blind-spot-footprints-dir /path/to/bs_assets/mp3d/footprints \
  --hazard-dynamics realistic --hazard-drop-mode disable \
  --vision-blind-spot-correction learned_soft_v2 --strict-online-rgbd \
  --scene-glb-root /path/to/mp3d_raw \
  --online-segformer-checkpoint checkpoints/segformer_b0_ft_indoor16 \
  --online-visual-ontology-json checkpoints/segformer_b0_ft_indoor16/icfm_indoor16_exact_label_v1.json \
  --strict-const-hysteresis --switch-penalty-mode const \
  --switch-penalty-const 0.15 --switch-penalty-alpha 1.0 \
  --output results_mp3d_3r_s0.json
```

### Pure From-Scratch Training (`Track B`)

```bash
RUN_ROOT=/path/to/trackB_runs CODE_DIR="$PWD" \
  bash trackB_pipeline/auto_chain_trackB.sh
```
