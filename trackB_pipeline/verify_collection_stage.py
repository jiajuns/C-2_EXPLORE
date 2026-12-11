#!/usr/bin/env python3
"""Exhaustive fail-closed shard completeness, exit-code, building coverage, and geodesic provenance verifier."""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path


def _building_key(scene_path: str) -> str:
    s = str(scene_path or "").strip()
    if not s:
        return ""
    m = re.search(r"hm3d_\d+_([A-Za-z0-9]+)", s)
    if m:
        return m.group(1)
    p = Path(s)
    return p.parent.name if p.name in ("map.yaml", "sim_config.yaml") else p.stem


def verify_stage(stage: str, jobs_json: Path, runs_dir: Path) -> int:
    import torch

    jobs = json.loads(jobs_json.read_text())
    errors = []
    total_samples = 0
    checked_geo = 0
    for idx, j in enumerate(jobs):
        if stage == "phase1":
            shard_name = f"{j['driver']}_r{j['R']}_shard_{j['shard']}"
            is_blindspot = True
        elif stage == "phase2":
            shard_name = f"p2_{j['mode']}_r{j['R']}_c{j['comm_loss_pct']}_shard_{j['shard']}"
            is_blindspot = (j["mode"] == "blindspot")
        else:
            raise ValueError(f"Unknown stage {stage!r}")

        sdir = runs_dir / shard_name
        if not sdir.is_dir():
            errors.append(f"job {idx} ({shard_name}): shard directory missing")
            continue

        rc_file = sdir / "exit_code.txt"
        if not rc_file.exists():
            errors.append(f"job {idx} ({shard_name}): exit_code.txt missing (killed or incomplete)")
            continue
        try:
            rc = int(rc_file.read_text().strip())
        except Exception as exc:
            errors.append(f"job {idx} ({shard_name}): corrupt exit_code.txt ({exc})")
            continue
        if rc != 0:
            errors.append(f"job {idx} ({shard_name}): non-zero exit code rc={rc}")
            continue

        expected_eps = len(j["scenes"])
        expected_buildings = {_building_key(s) for s in j["scenes"] if _building_key(s)}
        meta_file = sdir / "run_metadata.json"
        if not meta_file.exists():
            errors.append(f"job {idx} ({shard_name}): run_metadata.json missing")
            continue
        meta = json.loads(meta_file.read_text())
        eps_done = int(meta.get("episodes_completed", 0))
        if eps_done < expected_eps:
            errors.append(
                f"job {idx} ({shard_name}): episodes_completed={eps_done} < expected={expected_eps}"
            )
            continue

        pts = sorted(glob.glob(str(sdir / "samples" / "*.pt")))
        if len(pts) < expected_eps:
            errors.append(
                f"job {idx} ({shard_name}): only {len(pts)} .pt samples for {expected_eps} episodes"
            )
            continue
        total_samples += len(pts)

        # Exhaustively inspect EVERY sample in the shard (zero middle-sample blind spots!)
        observed_buildings = set()
        for p in pts:
            sample = torch.load(p, map_location="cpu", weights_only=False)
            smeta = sample.get("meta") or {}
            sc = smeta.get("scene")
            if not sc:
                errors.append(f"job {idx} ({shard_name}): missing meta.scene in {Path(p).name}")
                continue
            bkey = _building_key(str(sc))
            if bkey:
                observed_buildings.add(bkey)
            if is_blindspot:
                psrc = smeta.get("camera_path_source")
                rsrc = smeta.get("camera_risk_source")
                sfb_raw = smeta.get("camera_straight_line_fallback_count")
                if sfb_raw is None or isinstance(sfb_raw, bool):
                    errors.append(
                        f"job {idx} ({shard_name}) {Path(p).name}: missing required "
                        f"meta['camera_straight_line_fallback_count']"
                    )
                    continue
                try:
                    sfb = int(sfb_raw)
                except Exception:
                    errors.append(
                        f"job {idx} ({shard_name}) {Path(p).name}: invalid "
                        f"meta['camera_straight_line_fallback_count']={sfb_raw!r}"
                    )
                    continue
                if psrc != "delivered_geodesic" or rsrc != "server_ttt_memory_posterior" or sfb != 0:
                    errors.append(
                        f"job {idx} ({shard_name}) {Path(p).name}: expected geodesic/posterior/0-fallback, "
                        f"got path_source={psrc!r}, risk_source={rsrc!r}, straight_fallback={sfb}"
                    )
                checked_geo += 1

        missing_buildings = sorted(expected_buildings - observed_buildings)
        if missing_buildings:
            errors.append(
                f"job {idx} ({shard_name}): missing {len(missing_buildings)}/{len(expected_buildings)} "
                f"scheduled building(s): {missing_buildings[:5]}"
            )
        extra_buildings = sorted(observed_buildings - expected_buildings)
        if extra_buildings:
            errors.append(
                f"job {idx} ({shard_name}): found {len(extra_buildings)} unauthorized building(s) "
                f"not in scheduled shard list: {extra_buildings[:5]}"
            )

    if errors:
        print(f"[VERIFY_FAIL] stage={stage} failed with {len(errors)} error(s):", file=sys.stderr)
        for e in errors[:40]:
            print("  -", e, file=sys.stderr)
        return 1

    print(
        f"[VERIFY_OK] stage={stage} jobs={len(jobs)} total_samples={total_samples} "
        f"exhaustive_geodesic_checks={checked_geo}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["phase1", "phase2"])
    ap.add_argument("--jobs-json", required=True, type=Path)
    ap.add_argument("--runs-dir", required=True, type=Path)
    args = ap.parse_args()
    return verify_stage(args.stage, args.jobs_json, args.runs_dir)


if __name__ == "__main__":
    raise SystemExit(main())
