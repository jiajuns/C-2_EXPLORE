import json, re
from pathlib import Path

V = Path("/data/e1b_work/scale/v12d")
train = [l.strip() for l in (V / "train45_panel.txt").read_text().splitlines() if l.strip()]
dev = [l.strip() for l in (V / "dev16_panel.txt").read_text().splitlines() if l.strip()]

def pref(p):
    name = Path(p).parent.name
    m = re.match(r"^hm3d_(\d{5})_", name)
    return m.group(1) if m else name

assert set(train).isdisjoint(set(dev)), "LEAK: exact overlap"
assert {pref(x) for x in train}.isdisjoint({pref(x) for x in dev}), "LEAK: prefix overlap"

jobs = []
k = 0
for R, reps in ((3, 2), (4, 2), (6, 2), (2, 1), (8, 1)):
    eps = [s for _ in range(reps) for s in train]
    for c in range(0, len(eps), 10):
        jobs.append({"split": "train", "R": R, "driver": "hungarian", "shard": 700 + k, "scenes": eps[c:c+10]})
        k += 1

out = Path("/data/e1b_work/c2_v13_causal_collect/jobs_phase1.json")
out.write_text(json.dumps(jobs, indent=0))
n_eps = sum(len(j["scenes"]) for j in jobs)
print(f"[ZERO-LEAKAGE PASS] {len(jobs)} jobs, {n_eps} pure-causal hungarian episodes on 45 train scenes")
