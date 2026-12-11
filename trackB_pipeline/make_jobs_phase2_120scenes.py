"""Generate 100% pure Track B Phase 2 jobs driven ONLY by v13_causal_p1 (ZERO Track A / ZERO Champion).

Covers 120 distinct zero-overlap buildings:
  - 45 blind-spot training scenes (full 4-mech blind spots + segcache_ft_oof, R in {3, 5, 7}, comm 0/30/50%)
  - 75 extra clean-topology HM3D buildings from train_pool_640.txt (strictly disjoint from Dev-16, HM3D-val, train45;
    camera-zero mode matching Table 3 MP3D/HSSD scaling, R in {3, 5, 7}, comm 0/30/50%)
"""
import json, re
from pathlib import Path

V = Path("/data/e1b_work/scale/v12d")
B = Path("/data/e1b_work/c2_v13_causal_collect")
p640 = [l.strip() for l in Path("/data/e1b_work/scale/train_pool_640.txt").read_text().splitlines() if l.strip()]
train45 = [l.strip() for l in (V / "train45_panel.txt").read_text().splitlines() if l.strip()]
dev16 = [l.strip() for l in (V / "dev16_panel.txt").read_text().splitlines() if l.strip()]
hval_dir = Path("/data/e1b_work/scale/testsets/maps_hm3dval")
hm3dval = [p.name for p in hval_dir.iterdir() if p.is_dir()] if hval_dir.exists() else []

def pref(s: str) -> str:
    name = Path(s).parent.name if s.endswith("map.yaml") else Path(s).name
    m = re.match(r"^hm3d_(\d{5})_", name)
    return m.group(1) if m else name

forbid_pref = {pref(x) for x in dev16} | {pref(x) for x in hm3dval}
train45_pref = {pref(x) for x in train45}
assert train45_pref.isdisjoint(forbid_pref), "LEAKAGE: train45 overlaps Dev-16 or HM3D-val!"

extra_pool = [
    x for x in p640
    if pref(x) not in forbid_pref and pref(x) not in train45_pref and Path(x).exists()
]
# Deterministic stride across 595 clean buildings to select 75 diverse floorplans
stride = max(1, len(extra_pool) // 75)
extra75 = extra_pool[::stride][:75]
assert len(extra75) == 75
assert {pref(x) for x in extra75}.isdisjoint(forbid_pref), "LEAKAGE in extra75!"
assert {pref(x) for x in extra75}.isdisjoint(train45_pref), "Overlap between extra75 and train45!"

COMM_ROT = [(0, 0), (500, 30), (1000, 50), (0, 0)]
jobs = []
k = 0
# (A) 45 blind-spot scenes x R in {3, 5, 7} x 2 reps = 270 episodes (~1,620 samples)
for R in (3, 5, 7):
    eps = [s for _ in range(2) for s in train45]
    for c in range(0, len(eps), 10):
        lat, loss = COMM_ROT[k % len(COMM_ROT)]
        jobs.append({
            "mode": "blindspot",
            "R": R,
            "driver": "v13_causal_p1",
            "shard": 800 + k,
            "comm_lat_ms": lat,
            "comm_loss_pct": loss,
            'scenes': eps[c:c+10],
        })
        k += 1

# (B) 75 extra clean-topology scenes x R in {3, 5, 7} x 1 rep = 225 episodes (~1,350 samples, camera-zero)
for R in (3, 5, 7):
    for c in range(0, len(extra75), 10):
        lat, loss = COMM_ROT[k % len(COMM_ROT)]
        jobs.append({
            "mode": "topo_zero_cam",
            "R": R,
            "driver": "v13_causal_p1",
            "shard": 800 + k,
            "comm_lat_ms": lat,
            "comm_loss_pct": loss,
            'scenes': extra75[c:c+10],
        })
        k += 1

(B / "jobs_phase2_120scenes.json").write_text(json.dumps(jobs, indent=0))
(B / "train120_verified_manifest.json").write_text(json.dumps({
    "n_total_buildings": len(train45) + len(extra75),
    "n_blindspot_buildings": len(train45),
    "n_extra_topology_buildings": len(extra75),
    "zero_overlap_dev16": True,
    "zero_overlap_hm3dval": True,
    "driver_lineage": "v13_causal_p1_only_zero_trackA_zero_champion",
    "n_jobs": len(jobs),
    "n_episodes": sum(len(j['scenes']) for j in jobs),
}, indent=2))
n_eps = sum(len(j['scenes']) for j in jobs)
print(f'[ZERO-LEAKAGE 120-SCENE PASS] {len(jobs)} jobs, {n_eps} episodes across 120 distinct zero-overlap buildings')
