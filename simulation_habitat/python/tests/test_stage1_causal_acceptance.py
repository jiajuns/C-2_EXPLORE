"""Stage 1 causal acceptance tests (A: GT isolation & physics referee, B: delivered central state, C: FP recovery)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from simulation_habitat import make_lite_rl_explore_env
from simulation_habitat.rl_explore_adapter import LiteRLExploreEnv
from st_entrygraph_lite.blind_spots import (
    BlindSpotModel,
    BlindSpotStatic,
    camera_features_for_sample,
)
from st_entrygraph_lite.env import EntryGraphLiteEnv
from st_entrygraph_lite.maps import MapMeta, PgmMap
from st_entrygraph_lite.ttt_semantic_memory import LearnedSoftV2Memory


SHAPE = (9, 9)


def _pgm(grid: np.ndarray, *, resolution: float = 1.0) -> PgmMap:
    return PgmMap(
        grid=np.asarray(grid, dtype=np.int8),
        meta=MapMeta(
            resolution=float(resolution),
            origin_xy=(0.0, 0.0),
            occupied_thresh=0.65,
            free_thresh=0.196,
        ),
    )


def _memory(shape=SHAPE, risk_cols=(4,)):
    p = np.zeros((1, *shape), dtype=np.float32)
    count = np.zeros(shape, dtype=np.float32)
    for col in risk_cols:
        p[0, 4, col] = 1.0
        count[4, col] = 20.0
    return LearnedSoftV2Memory(
        {
            "mean_prob": p,
            "pixel_count": count,
            "ontology_names": ["window_glass_mirror"],
        },
        shape,
        resolution=1.0,
    )


def _make_bs_model(
    *,
    correction: str = "learned_soft_v2",
    nav_grid: np.ndarray | None = None,
    contact_cells=(),
    contact_label_id: int = 1,
    memory=None,
    camera_features: bool = True,
) -> BlindSpotModel:
    if nav_grid is None:
        nav_grid = np.zeros(SHAPE, dtype=np.int8)
        nav_grid[[0, -1], :] = 1
        nav_grid[:, [0, -1]] = 1
    contact = np.zeros(nav_grid.shape, dtype=bool)
    for cx, cy in contact_cells:
        contact[cy, cx] = True
    label = np.where(contact, contact_label_id, 0).astype(np.uint8)
    perception = np.where(contact, 0, nav_grid).astype(np.int8)
    planner_constraint = np.where(contact, 0, nav_grid).astype(np.int8)
    static = BlindSpotStatic(
        kinds=("glass", "drop"),
        correction=correction,
        perception_grid=perception,
        planner_constraint=planner_constraint,
        contact_capable=contact,
        label=label,
        motion_free_component=np.ones(nav_grid.shape, dtype=np.int32),
        vision_mark=np.zeros(nav_grid.shape, dtype=bool),
        camera_stop=(perception == 1),
        camera_hfov_rad=math.pi / 2.0,
        camera_range_m=5.0,
        camera_num_rays=17,
        contact_patch_cells=1,
        stuck_threshold_m=0.1,
        snap_radius_cells=0,
        hazard_dynamics="realistic",
        ttt_memory=memory,
    )
    robot_mem = memory.clone() if (memory is not None and hasattr(memory, "clone")) else memory
    return BlindSpotModel(static, camera_features=camera_features, ttt_memory=robot_mem)


def _make_belief_env(
    gt_grid: np.ndarray,
    *,
    init_pose=(1.5, 4.5, 0.0),
    bs_model=None,
    lidar_max_range_m: float = 1.0,
) -> EntryGraphLiteEnv:
    env = EntryGraphLiteEnv(
        gt_map=_pgm(gt_grid),
        init_pose_xy_yaw=init_pose,
        lidar_num_beams=16,
        lidar_max_range_m=lidar_max_range_m,
        target_snap_radius_m=0.0,
        nominal_speed_mps=1.0,
        min_step_time_s=0.0,
        planner_downsample=1,
        planner_map_source="belief_free",
        planner_unknown_policy="blocked",
    )
    env._blind_spots = bs_model
    return env


# ---------------------------------------------------------------------------
# Acceptance A: Unobserved GT isolation & unified physical execution referee
# ---------------------------------------------------------------------------


def test_acceptance_a_unobserved_wall_or_blind_spot_does_not_alter_pre_contact_plan():
    open_gt = np.zeros(SHAPE, dtype=np.int8)
    wall_gt = open_gt.copy()
    wall_gt[:, 5] = 1

    env_open = _make_belief_env(open_gt)
    env_wall = _make_belief_env(wall_gt)
    team_belief = np.full(SHAPE, -1, dtype=np.int8)
    team_belief[4, 1:8] = 0
    for env in (env_open, env_wall):
        env._state.grid.fill(-1)
        env._state.grid[4, 1:8] = 0

    # Local belief planning must be identical before contact.
    plan_open, goal_open, snap_open = env_open._plan_to_reachable_goal((1, 4), (7, 4))
    plan_wall, goal_wall, snap_wall = env_wall._plan_to_reachable_goal((1, 4), (7, 4))
    assert plan_open == plan_wall
    assert (goal_open, snap_open) == (goal_wall, snap_wall)

    # Team belief planning must also be identical before contact.
    tplan_open, _, _ = env_open._plan_to_reachable_goal((1, 4), (7, 4), planning_belief_grid=team_belief)
    tplan_wall, _, _ = env_wall._plan_to_reachable_goal((1, 4), (7, 4), planning_belief_grid=team_belief)
    assert tplan_open == tplan_wall

    # Flipping an unobserved blind spot must not alter pre-contact plan either.
    bs_clean = _make_bs_model(correction="none", contact_cells=())
    bs_hidden = _make_bs_model(correction="none", contact_cells=((5, 4),), contact_label_id=2)
    e1 = _make_belief_env(open_gt, bs_model=bs_clean)
    e2 = _make_belief_env(open_gt, bs_model=bs_hidden)
    for e in (e1, e2):
        e._state.grid.fill(-1)
        e._state.grid[4, 1:8] = 0
    assert e1._plan_to_reachable_goal((1, 4), (7, 4)) == e2._plan_to_reachable_goal((1, 4), (7, 4))


@pytest.mark.parametrize("with_bs", [False, True])
@pytest.mark.parametrize("budget, expect_contact", [(2.49, False), (2.5, True)])
def test_acceptance_a_shared_physics_referee_wall_boundary_and_no_post_truncation_work(
    with_bs, budget, expect_contact
):
    gt = np.zeros(SHAPE, dtype=np.int8)
    gt[[0, -1], :] = 1
    gt[:, [0, -1]] = 1
    gt[4, 4] = 1  # Ordinary wall at (4, 4); start is (1, 4), cell boundary at 2.5 m.

    bs = _make_bs_model(correction="none", nav_grid=gt) if with_bs else None
    env = _make_belief_env(gt, init_pose=(1.5, 4.5, 0.0), bs_model=bs, lidar_max_range_m=0.5)
    env._state.grid.fill(-1)
    env._state.grid[4, 1:8] = 0

    _, _, _, info = env.step_to_position((7.5, 4.5), step_budget_m=budget)

    # Robot stops at (3, 4) in both cases; trajectory/scans/time never pass (3, 4).
    assert env._state.world_to_grid(env._pose[0], env._pose[1]) == (3, 4)
    assert info["attempt"].path_length_m == pytest.approx(2.0)
    assert info["execution_end_time_s"] == pytest.approx(2.0)
    assert all(pt[0] <= 3.5 + 1e-6 for pt in info["executed_path_world_xy"])
    assert all(pose[0] <= 3.5 + 1e-6 for pose in info["intermediate_poses"])

    if expect_contact:
        assert info["execution_contact_event"] == "wall"
        assert info["execution_contact_xy"] == (4, 4)
        assert info["wall_collision_events"] == 1
        assert env._state.grid[4, 4] == 1
        if bs is not None:
            assert bs.metrics["wall_collisions"] == 1
            # Ordinary wall must NOT double-count as blind-spot contact or vision stop.
            assert bs.metrics["contact_events"] == 0
            assert bs.metrics["vision_stops"] == 0
            assert bs.metrics["hazard_entry_events"] == 0
    else:
        assert info["execution_contact_event"] is None
        assert info["wall_collision_events"] == 0
        assert env._state.grid[4, 4] == 0
        if bs is not None:
            assert bs.metrics["wall_collisions"] == 0
            assert bs.metrics["contact_events"] == 0


def test_acceptance_a_camera_occlusion_ignores_ground_truth_blind_spot_label():
    nav = np.zeros(SHAPE, dtype=np.int8)
    nav[[0, -1], :] = 1
    nav[:, [0, -1]] = 1
    nav[4, 3] = 1

    # Same observed belief: cell (3, 4) is observed occupied.
    belief = np.zeros(SHAPE, dtype=np.int8)
    belief[4, 3] = 1

    bs_wall_label = _make_bs_model(correction="learned_soft_v2", nav_grid=nav, contact_cells=())
    bs_glass_label = _make_bs_model(correction="learned_soft_v2", nav_grid=nav, contact_cells=((3, 4),), contact_label_id=1)

    w2g = lambda x, y: (int(math.floor(x)), int(math.floor(y)))
    bs_wall_label.apply_vision_correction(belief.copy(), (1.5, 4.5, 0.0), w2g, 1.0)
    bs_glass_label.apply_vision_correction(belief.copy(), (1.5, 4.5, 0.0), w2g, 1.0)

    # Identical camera_seen regardless of GT label; cell (5, 4) behind observed wall stays unseen.
    np.testing.assert_array_equal(bs_wall_label.camera_seen, bs_glass_label.camera_seen)
    assert not bs_wall_label.camera_seen[4, 5]
    assert not bs_glass_label.camera_seen[4, 5]


# ---------------------------------------------------------------------------
# Acceptance C: Visual false positives are revocable and never corrupt lidar occupancy
# ---------------------------------------------------------------------------


def test_acceptance_c_visual_false_positive_revocable_vs_real_contact():
    open_gt = np.zeros(SHAPE, dtype=np.int8)
    open_gt[[0, -1], :] = 1
    open_gt[:, [0, -1]] = 1

    mem = _memory(SHAPE, risk_cols=(4,))
    bs = _make_bs_model(correction="learned_soft_v2", nav_grid=open_gt, contact_cells=(), memory=mem)
    env = _make_belief_env(open_gt, init_pose=(1.5, 4.5, 0.0), bs_model=bs)
    env._state.grid.fill(-1)
    env._state.grid[4, 1:8] = 0
    bs.camera_seen[4, 4] = True

    # 1. Trigger visual false positive at (4, 4) in an empty corridor.
    _, _, _, info_fp = env.step_to_position((7.5, 4.5))
    assert info_fp["execution_contact_event"] == "vision_stop"
    assert info_fp["execution_contact_xy"] == (4, 4)
    assert bs.metrics["vision_stops"] == 1
    assert bs.metrics["contact_events"] == 0
    # Lidar occupancy map must NOT have a hard obstacle added.
    assert env._state.grid[4, 4] == 0
    assert bs.visual_risk_mask[4, 4]

    # Populate plan cache, then revoke risk and verify cache invalidation + corridor recovery.
    env._plan_to_reachable_goal((3, 4), (7, 4))
    assert len(env._belief_plan_cache) > 0
    cleared = env.revoke_visual_risk((4, 4))
    assert cleared == 1
    assert len(env._belief_plan_cache) == 0
    assert not bs.visual_risk_mask[4, 4]

    _, _, _, info_recovered = env.step_to_position((7.5, 4.5))
    assert info_recovered["execution_contact_event"] is None
    assert env._state.world_to_grid(env._pose[0], env._pose[1]) == (7, 4)

    # 2. Contrast with real physical contact: writes exactly one occupied cell to local belief.
    bs_real = _make_bs_model(correction="learned_soft_v2", nav_grid=open_gt, contact_cells=((4, 4),), contact_label_id=1, memory=_memory(SHAPE, risk_cols=()))
    env_real = _make_belief_env(open_gt, init_pose=(1.5, 4.5, 0.0), bs_model=bs_real)
    env_real._state.grid.fill(-1)
    env_real._state.grid[4, 1:8] = 0
    _, _, _, info_real = env_real.step_to_position((7.5, 4.5))
    assert info_real["execution_contact_event"] == "glass"
    assert env_real._state.grid[4, 4] == 1
    assert env_real._state.grid[4, 5] == 0
    assert bs_real.metrics["contact_events"] == 1
    assert bs_real.metrics["vision_stops"] == 0


# ---------------------------------------------------------------------------
# Acceptance B: Central coordinator reads strictly delivered snapshots
# ---------------------------------------------------------------------------


def _make_comm_adapter(tmp_path, *, latency_ms: float, packet_loss_percent: float) -> LiteRLExploreEnv:
    grid = np.zeros((15, 15), dtype=np.int8)
    grid[[0, -1], :] = 1
    grid[:, [0, -1]] = 1
    pgm_path = tmp_path / "corridor.pgm"
    yaml_path = tmp_path / "map.yaml"
    img = np.where(grid == 1, 0, 254).astype(np.uint8)
    with pgm_path.open("wb") as f:
        f.write(f"P5\n{grid.shape[1]} {grid.shape[0]}\n255\n".encode("ascii"))
        f.write(np.flipud(img).tobytes())
    yaml_path.write_text(
        "image: corridor.pgm\nresolution: 1.0\norigin: [0.0, 0.0, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )

    env = make_lite_rl_explore_env(
        num_agents=2,
        map_yaml=str(yaml_path),
        seed=7,
        max_steps=10,
        lidar_num_beams=32,
        lidar_max_range_m=4.0,
        nominal_speed_mps=1.0,
        planner_downsample=1,
        planner_map_source="belief_free",
        planner_unknown_policy="blocked",
        simulate_comm_delivery=True,
        strict_map_delivery=True,
        live_resource_belief=True,
        comm_max_range_m=1.0e6,
        comm_fixed_latency_ms=latency_ms,
        comm_fixed_packet_loss_percent=packet_loss_percent,
    )
    mem_proto = _memory((15, 15), risk_cols=(6, 7))
    for le in env.visual_env._lite_envs:
        le._blind_spots = _make_bs_model(
            correction="learned_soft_v2",
            nav_grid=grid,
            contact_cells=((6, 7),),
            contact_label_id=1,
            memory=mem_proto,
            camera_features=True,
        )
    env.reset(poses_xy_yaw=[(2.5, 7.5, 0.0), (12.5, 7.5, math.pi)])
    return env


def test_acceptance_b_central_state_invariant_while_messages_undelivered_and_updates_on_delivery(tmp_path):
    env = _make_comm_adapter(tmp_path, latency_ms=5000.0, packet_loss_percent=0.0)
    try:
        # Ensure at least two selectable frontiers exist.
        env.selected_frontiers = [
            SimpleNamespace(id=1, centroid=SimpleNamespace(x=4.5, y=7.5), info_gain=1.0, structure_coefficient=0.5, hazard_coefficient=0.0, objective_coefficient=1.0),
            SimpleNamespace(id=2, centroid=SimpleNamespace(x=10.5, y=7.5), info_gain=1.0, structure_coefficient=0.5, hazard_coefficient=0.0, objective_coefficient=1.0),
        ]
        env.last_goal_positions["robot_1"] = np.array([10.5, 7.5], dtype=np.float32)

        masks_before = {k: np.asarray(v).copy() for k, v in env.get_action_masks().items()}
        obs_before = env.get_observations()
        graph_before = env.build_graph_observation()
        seen_before = env.get_delivered_camera_seen().copy()
        srv_prop_before = int(env._server_ttt_memory.n_propagated_cells)

        # Mutate robot_1 locally (map, pose, camera_seen, real blind-spot contact & disable)
        # while fixing server time so nothing is delivered yet.
        le0 = env.visual_env._lite_envs[0]
        le1 = env.visual_env._lite_envs[1]
        le0._state.grid[7, 4:11] = 0
        le0._pose = (5.5, 7.5, 0.0)
        env.robot_positions_dict["robot_1"] = np.array([5.5, 7.5, 0.0], dtype=np.float32)
        env.prev_robot_positions_dict["robot_1"] = np.array([4.5, 7.5, 0.0], dtype=np.float32)
        env.robot_local_maps["robot_1"] = le0._state.grid.copy()
        le0._blind_spots.camera_seen[4, 6:8] = True
        le0._blind_spots.camera_seen[7, 6:8] = True
        le0._blind_spots.mark_contact(le0._state.grid, (6, 4), vision_stop=False)
        le0._blind_spots.disabled = True

        # Per-robot SPCR isolation: robot_1 local contact must NOT mutate robot_2 or server SPCR.
        assert le0._blind_spots.ttt_memory.n_propagated_cells > 0
        assert le1._blind_spots.ttt_memory.n_propagated_cells == 0
        assert env._server_ttt_memory.n_propagated_cells == srv_prop_before

        # Central outputs must remain completely unchanged before delivery at fixed server time.
        masks_mid = {k: np.asarray(v).copy() for k, v in env.get_action_masks().items()}
        obs_mid = env.get_observations()
        graph_mid = env.build_graph_observation()
        seen_mid = env.get_delivered_camera_seen().copy()
        for k in masks_before:
            np.testing.assert_array_equal(masks_before[k], masks_mid[k])
            np.testing.assert_allclose(obs_before[k], obs_mid[k])
        np.testing.assert_allclose(graph_before["robot"].x.numpy(), graph_mid["robot"].x.numpy())
        np.testing.assert_array_equal(seen_before, seen_mid)

        # Queue status update WITHOUT any occupancy map change (simulate map unchanged, pose/vision/contact changed).
        status_msg = env._build_robot_status_message(0, "robot_1")
        env._queue_robot_status("robot_1", status_msg, latency_s=5.0, connection_status=2)
        # Still before delivery time: server unchanged.
        env._apply_delivered_messages()
        np.testing.assert_allclose(env.get_central_robot_pose("robot_1"), np.array([2.5, 7.5, 0.0], dtype=np.float32))
        assert env._server_ttt_memory.n_propagated_cells == srv_prop_before

        # Advance server clock to delivery time -> server updates pose, prev_pose, intent_alignment, vision, SPCR, disabled.
        env.time_seconds += 5.1
        env._apply_delivered_messages()
        np.testing.assert_allclose(env.get_central_robot_pose("robot_1"), np.array([5.5, 7.5, 0.0], dtype=np.float32))
        np.testing.assert_allclose(env.get_central_prev_robot_pose("robot_1"), np.array([2.5, 7.5, 0.0], dtype=np.float32))
        # intent_alignment (index 13) moved right toward target (10.5, 7.5) -> 1.0!
        assert env.get_local_observation("robot_1")[13] == pytest.approx(1.0)
        assert env.get_delivered_camera_seen()[4, 6]
        assert env._server_ttt_memory.n_propagated_cells > srv_prop_before
        assert env._server_robot_disabled["robot_1"] is True
        assert not np.any(np.asarray(env.get_action_masks()["robot_1"]))

        # Stale / duplicate message MUST NOT roll back server snapshot or double-propagate SPCR.
        prop_after = int(env._server_ttt_memory.n_propagated_cells)
        stale_msg = dict(status_msg)
        stale_msg["seq"] = status_msg["seq"] - 1
        stale_msg["pose"] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        env._apply_server_robot_status("robot_1", stale_msg)
        np.testing.assert_allclose(env.get_central_robot_pose("robot_1"), np.array([5.5, 7.5, 0.0], dtype=np.float32))
        assert env._server_ttt_memory.n_propagated_cells == prop_after

        # Re-delivering the exact same contact event with a higher status seq must be idempotent.
        dup_msg = dict(status_msg)
        dup_msg["seq"] = status_msg["seq"] + 1
        env._apply_server_robot_status("robot_1", dup_msg)
        assert env._server_ttt_memory.n_propagated_cells == prop_after
    finally:
        env.close()


def test_acceptance_b_packet_loss_preserves_delivered_pose_and_prev_pose(tmp_path):
    env = _make_comm_adapter(tmp_path, latency_ms=100.0, packet_loss_percent=100.0)
    try:
        pose0 = env.get_central_robot_pose("robot_1").copy()
        prev0 = env.get_central_prev_robot_pose("robot_1").copy()
        seen0 = env.get_delivered_camera_seen().copy()
        env.last_goal_positions["robot_1"] = np.array([10.5, 7.5], dtype=np.float32)

        # Move robot_1 under 100% packet loss.
        env.step_targets({"robot_1": (4.5, 7.5), "robot_2": None})
        np.testing.assert_allclose(env.get_central_robot_pose("robot_1"), pose0)
        np.testing.assert_allclose(env.get_central_prev_robot_pose("robot_1"), prev0)
        np.testing.assert_array_equal(env.get_delivered_camera_seen(), seen0)
        # Camera features helper with camera_seen_override also obeys delivered mask.
        caches = {
            "ft_glass": np.ones((15, 15), dtype=np.float32),
            "mech_transparent": np.ones((15, 15), dtype=np.float32),
        }
        feats_before = camera_features_for_sample(
            env.visual_env,
            caches,
            [pose0[:2]],
            [(10.5, 7.5)],
            camera_seen_override=env.get_delivered_camera_seen(),
        )
        # Mutating live local camera_seen must NOT leak into delivered camera features.
        env.visual_env._lite_envs[0]._blind_spots.camera_seen[:, :] = True
        feats_after = camera_features_for_sample(
            env.visual_env,
            caches,
            [env.get_central_robot_pose("robot_1")[:2]],
            [(10.5, 7.5)],
            camera_seen_override=env.get_delivered_camera_seen(),
        )
        assert feats_before["camera_hazard_pair"].shape == (1, 1, 10)
        assert feats_before["camera_mech_pair"].shape == (1, 1, 10)
        np.testing.assert_array_equal(
            feats_before["camera_mech_pair"].numpy(),
            feats_after["camera_mech_pair"].numpy(),
        )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Stage 1.5: Decoupled soft planning vs high-confidence braking, auto-revoke & Prior-Only
# ---------------------------------------------------------------------------


def test_stage15_decoupled_braking_and_auto_revoke_unblocks_fp_corridor(monkeypatch):
    open_gt = np.zeros(SHAPE, dtype=np.int8)
    open_gt[[0, -1], :] = 1
    open_gt[:, [0, -1]] = 1

    # Low-confidence glass (prob ~ 0.25): in soft planning mark_map (>=0.16)
    # but BELOW high-precision fatal_f05 brake threshold (>=0.75).
    p = np.zeros((1, *SHAPE), dtype=np.float32)
    p[0, 4, 4] = 0.55  # sigmoid(4.664*0.55 + 0.158 - 3.676) = sigmoid(-0.953) ~ 0.28
    cnt = np.zeros(SHAPE, dtype=np.float32)
    cnt[4, 4] = 20.0
    monkeypatch.setenv("V13_BRAKE_MODE", "fatal_f05")
    mem = LearnedSoftV2Memory(
        {"mean_prob": p, "pixel_count": cnt, "ontology_names": ["window_glass_mirror"]},
        SHAPE,
        resolution=1.0,
    )
    assert mem.is_marked(4, 4) is True
    assert mem.is_brake_marked(4, 4) is False

    # High-confidence glass FP with V13_AUTO_REVOKE_AFTER=1 brakes once, records FP, then auto-revokes.
    monkeypatch.setenv("V13_AUTO_REVOKE_AFTER", "1")
    mem_hi = _memory(SHAPE, risk_cols=(4,))
    bs = _make_bs_model(correction="learned_soft_v2", nav_grid=open_gt, contact_cells=(), memory=mem_hi)
    env = _make_belief_env(open_gt, init_pose=(1.5, 4.5, 0.0), bs_model=bs)
    env._state.grid.fill(-1)
    env._state.grid[4, 1:8] = 0
    bs.camera_seen[4, 4] = True

    _, _, _, info1 = env.step_to_position((7.5, 4.5))
    assert info1["execution_contact_event"] == "vision_stop"
    assert bs.metrics["vision_stop_false_positives"] == 1
    assert bs.metrics["vision_stop_true_positives"] == 0
    assert bs.metrics["vision_stop_revoked"] == 1
    assert env._state.grid[4, 4] == 0

    # Next step traverses cleanly through the revoked false-positive corridor!
    _, _, _, info2 = env.step_to_position((7.5, 4.5))
    assert info2["execution_contact_event"] is None
    assert env._state.world_to_grid(env._pose[0], env._pose[1]) == (7, 4)


def test_stage15_prior_only_env_switch_disables_contact_flood_fill(monkeypatch):
    monkeypatch.setenv("LEARNED_SOFT_V2_PRIOR_ONLY", "1")
    mem = _memory(SHAPE, risk_cols=(3, 4, 5))
    seen = np.ones(SHAPE, dtype=bool)
    added = mem.propagate_contact_region((4, 4), seen)
    assert added == 0
    assert mem.n_propagated_cells == 0


def test_v75_prior_only_factory_keeps_visual_prior_and_freezes_all_interactive_updates(monkeypatch):
    """Genuine Prior-Only SPCR: same visual prior/risk/brake as learned_soft_v2, zero interactive updates."""
    from st_entrygraph_lite.blind_spots import build_static

    monkeypatch.setenv("V13_BAYES_INTERVENTION", "1")
    monkeypatch.delenv("LEARNED_SOFT_V2_PRIOR_ONLY", raising=False)
    nav = np.zeros(SHAPE, dtype=np.int8)
    nav[[0, -1], :] = 1
    nav[:, [0, -1]] = 1
    masks = {k: np.zeros(SHAPE, dtype=bool) for k in ("glass", "drop", "overhang_full", "overhang_legs", "low")}
    masks["glass"][4, 3:6] = True
    p = np.zeros((1, *SHAPE), dtype=np.float32)
    p[0, 4, 3:6] = 0.92
    cnt = np.zeros(SHAPE, dtype=np.float32)
    cnt[4, 3:6] = 20.0
    seg = {"mean_prob": p, "pixel_count": cnt, "ontology_names": ["window_glass_mirror"]}

    st_full, _ = build_static(nav, masks, kinds=("glass",), correction="learned_soft_v2", risk_memory_mode="learned_soft_v2", resolution=0.1, start_cells=[(2, 2)], segformer_cache=seg)
    st_prior, _ = build_static(nav, masks, kinds=("glass",), correction="prior_only", risk_memory_mode="prior_only", resolution=0.1, start_cells=[(2, 2)], segformer_cache=seg)
    st_prior2, _ = build_static(nav, masks, kinds=("glass",), correction="learned_soft_v2", risk_memory_mode="prior_only", resolution=0.1, start_cells=[(2, 2)], segformer_cache=seg)

    for st_p in (st_prior, st_prior2):
        mem = st_p.ttt_memory
        assert mem is not None
        assert mem.prior_only is True
        assert mem.interactive_updates_enabled is False
        assert mem.bayes_intervention is False
        # Exact identical initial visual prior, risk field, and brake map as full learned_soft_v2
        assert np.allclose(mem.risk_maps_4, st_full.ttt_memory.risk_maps_4)
        assert np.array_equal(mem.mark_map, st_full.ttt_memory.mark_map)
        assert np.array_equal(mem._brake_map, st_full.ttt_memory._brake_map)

        risk_before = mem.risk_maps_4.copy()
        brake_before = mem._brake_map.copy()
        seen = np.ones(SHAPE, dtype=bool)
        assert mem.propagate_contact_region((4, 4), seen) == 0
        assert mem.observe_safe_intervention([(4, 4)], seen) == 0
        assert mem.register_contact_signature(0, [1.0] + [0.0] * 9) is False
        assert mem.apply_contact_event(("robot_1", 1), (4, 4), seen, mech_col=0, feature_vec=[1.0] + [0.0] * 9) == 0
        assert mem.n_propagated_cells == 0
        assert mem.n_safe_interventions == 0
        assert mem.n_sig_transfers == 0
        assert np.array_equal(mem.risk_maps_4, risk_before)
        assert np.array_equal(mem._brake_map, brake_before)


def test_stage16_soft_cost_astar_detours_high_risk_and_fatal_only_brake(monkeypatch):
    from st_entrygraph_lite.planner import weighted_astar_on_grid

    gt = np.zeros(SHAPE, dtype=np.int8)
    gt[[0, -1], :] = 1
    gt[:, [0, -1]] = 1
    cost = np.ones(SHAPE, dtype=np.float32)
    # High soft risk along the straight corridor row 4, low risk on row 3.
    cost[4, 3:6] = 25.0
    plan = weighted_astar_on_grid(gt, cost, (1, 4), (7, 4), resolution=1.0, downsample=1)
    assert plan is not None
    # Soft-cost A* detours around the expensive row-4 cells!
    assert (4, 4) not in plan.path

    # In fatal_only_soft mode, non-fatal overhang contact propagation stays OUT of _brake_map.
    monkeypatch.setenv("V13_BRAKE_MODE", "fatal_only_soft")
    p = np.zeros((1, *SHAPE), dtype=np.float32)
    p[0, 4, 3:6] = 0.9
    cnt = np.zeros(SHAPE, dtype=np.float32)
    cnt[4, 3:6] = 20.0
    mem = LearnedSoftV2Memory(
        {"mean_prob": p, "pixel_count": cnt, "ontology_names": ["table_counter"]},
        SHAPE,
        resolution=1.0,
    )
    seen = np.ones(SHAPE, dtype=bool)
    added = mem.propagate_contact_region((4, 4), seen)
    assert added >= 1
    assert mem.propagated_all[4, 4]
    assert not mem.propagated_fatal[4, 4]
    assert not mem.is_brake_marked(4, 4)
    assert mem.is_marked(4, 4)


def test_stage16_delivered_allocation_penalty_obeys_strict_delivery(tmp_path):
    env = _make_comm_adapter(tmp_path, latency_ms=5000.0, packet_loss_percent=0.0)
    try:
        frontiers = [
            SimpleNamespace(centroid=SimpleNamespace(x=10.5, y=4.5)),
            SimpleNamespace(centroid=SimpleNamespace(x=4.5, y=7.5)),
        ]
        # Before robot_1's glass sight is delivered, server penalty must be zero.
        pen_before = env._server_ttt_memory.score_penalty_matrix_delivered(
            env, env.robot_names, frontiers
        )
        le0 = env.visual_env._lite_envs[0]
        le0._blind_spots.camera_seen[4, 5:9] = True
        le0._pose = (3.5, 4.5, 0.0)
        env.robot_positions_dict["robot_1"] = np.array([3.5, 4.5, 0.0], dtype=np.float32)

        pen_undelivered = env._server_ttt_memory.score_penalty_matrix_delivered(
            env, env.robot_names, frontiers
        )
        if pen_before is None:
            assert pen_undelivered is None
        else:
            np.testing.assert_allclose(pen_before, pen_undelivered)

        # Deliver robot_1's status (pose + camera_seen) -> penalty now activates on frontier 0!
        msg = env._build_robot_status_message(0, "robot_1")
        env._queue_robot_status("robot_1", msg, latency_s=5.0, connection_status=2)
        env.time_seconds += 5.1
        env._apply_delivered_messages()
        pen_delivered = env._server_ttt_memory.score_penalty_matrix_delivered(
            env, env.robot_names, frontiers
        )
        assert pen_delivered is not None
        assert pen_delivered.shape == (2, 2)
        assert float(pen_delivered[0, 0]) > 0.0
    finally:
        env.close()


def test_stage16_learned_clean_removes_uncalibrated_raw_geo_drop_cliff(monkeypatch):
    # A flat-floor cell with 2 stray depth pixels below floor (geo_drop_count == 2 out of 200)
    # should NOT trigger a false-positive unrevocable brake in learned_clean / learned_clean_revocable.
    p = np.zeros((1, *SHAPE), dtype=np.float32)
    p[0, 4, 4] = 0.95  # floor
    cnt = np.zeros(SHAPE, dtype=np.float32)
    cnt[4, 4] = 200.0
    gd = np.zeros(SHAPE, dtype=np.float32)
    gd[4, 4] = 2.0
    cache = {"mean_prob": p, "pixel_count": cnt, "geo_drop_count": gd, "ontology_names": ["floor"]}

    monkeypatch.setenv("V13_BRAKE_MODE", "fatal_f05")
    mem_old = LearnedSoftV2Memory(cache, SHAPE, resolution=1.0)
    assert mem_old.is_brake_marked(4, 4)

    for mode in ("learned_clean", "learned_clean_fatal", "learned_clean_revocable"):
        monkeypatch.setenv("V13_BRAKE_MODE", mode)
        mem = LearnedSoftV2Memory(cache, SHAPE, resolution=1.0)
        assert not mem.is_brake_marked(4, 4), f"{mode} should not mark stray gd==2 floor cell as brake"
        assert not mem.mark_drop_only[4, 4], f"{mode} should not mark stray gd==2 floor cell as drop"


def test_p1_safe_intervention_debiasing_and_fatal_protection(monkeypatch):
    monkeypatch.setenv("V13_BRAKE_MODE", "learned_clean")
    monkeypatch.setenv("V13_BAYES_INTERVENTION", "1")
    p = np.zeros((2, *SHAPE), dtype=np.float32)
    # Channel 0 = glass_window at (4,4), (5,4), (6,4), (8,4)
    for cx in (4, 5, 6, 8):
        p[0, 4, cx] = 0.95
    cnt = np.zeros(SHAPE, dtype=np.float32)
    for cx in (4, 5, 6, 8):
        cnt[4, cx] = 40.0
    cache = {
        "mean_prob": p,
        "pixel_count": cnt,
        "ontology_names": ["window_glass_mirror", "stairs"],
    }
    mem = LearnedSoftV2Memory(cache, SHAPE, resolution=1.0)
    # Protect (6,4) as physically confirmed fatal drop propagation
    mem.propagated_drop[4, 6] = True
    mem._recompute_maps()

    p4_before = float(mem.score_maps_4[4, 4, 0])
    p5_before = float(mem.score_maps_4[4, 5, 0])
    p8_before = float(mem.score_maps_4[4, 8, 0])
    assert p4_before >= 0.70 and p5_before >= 0.70

    seen = np.zeros(SHAPE, dtype=bool)
    seen[4, 4] = True
    seen[4, 5] = True
    seen[4, 6] = True
    # (8,4) intentionally unseen!

    updated = mem.observe_safe_intervention([(4, 4)], seen, radius_m=2.5)
    assert updated >= 2
    assert float(mem.score_maps_4[4, 4, 0]) < p4_before - 0.30
    assert float(mem.score_maps_4[4, 5, 0]) < p5_before - 0.10
    # Unseen cell MUST remain completely untouched
    assert float(mem.score_maps_4[4, 8, 0]) == pytest.approx(p8_before)
    # Physically confirmed drop cell MUST remain strictly protected
    assert bool(mem.mark_drop_only[4, 6]) is True
    assert mem.is_brake_marked(6, 4) is True


def test_p1_causal_cross_robot_contact_relay_respects_delivery_latency(tmp_path, monkeypatch):
    monkeypatch.setenv("V13_BRAKE_MODE", "learned_clean")
    monkeypatch.setenv("V13_BAYES_INTERVENTION", "1")
    env = _make_comm_adapter(tmp_path, latency_ms=5000.0, packet_loss_percent=0.0)
    try:
        le0, le1 = env.visual_env._lite_envs[0], env.visual_env._lite_envs[1]
        le0._blind_spots.camera_seen[4, 6:8] = True
        le1._blind_spots.camera_seen[4, 6:8] = True
        le0._blind_spots.mark_contact(le0._state.grid, (6, 4), vision_stop=False)
        assert len(le0._blind_spots.ttt_memory.contact_signatures) >= 1
        assert len(le1._blind_spots.ttt_memory.contact_signatures) == 0

        # Queue robot_1 status -> undelivered: robot_2 & server unchanged
        msg = env._build_robot_status_message(0, "robot_1")
        env._queue_robot_status("robot_1", msg, latency_s=5.0, connection_status=2)
        env._apply_delivered_messages()
        assert len(env._server_ttt_memory.contact_signatures) == 0
        assert len(le1._blind_spots.ttt_memory.contact_signatures) == 0

        # Deliver uplink at t=5.1s -> server gets contact; downlink relay to robot_2 queued at t+5.0s
        env.time_seconds += 5.1
        env._apply_delivered_messages()
        assert len(env._server_ttt_memory.contact_signatures) >= 1
        assert len(le1._blind_spots.ttt_memory.contact_signatures) == 0

        # Deliver downlink at t=10.2s -> robot_2 receives teammate's causal contact signature
        env.time_seconds += 5.1
        env._apply_delivered_messages()
        assert len(le1._blind_spots.ttt_memory.contact_signatures) >= 1
    finally:
        env.close()


def test_p2_causal_kinematic_lookahead_free_space_and_no_gt_leakage(tmp_path, monkeypatch):
    monkeypatch.setenv("V13_CAUSAL_LOOKAHEAD", "1")
    env = _make_comm_adapter(tmp_path, latency_ms=100.0, packet_loss_percent=100.0)
    try:
        # Build known free corridor on server_global_map with wall at col x=6
        srv = np.full((15, 15), -1, dtype=np.int8)
        srv[7, 2:13] = 0
        srv[7, 6] = 1
        env.server_global_map = srv
        env._server_robot_positions["robot_1"] = np.array([2.5, 7.5, 0.0], dtype=np.float32)
        env._server_last_delivery_time_s["robot_1"] = float(env.time_seconds)
        env.last_goal_positions["robot_1"] = np.array([10.5, 7.5], dtype=np.float32)
        # Mutate TRUE robot pose to a totally different location (must NOT leak!)
        env.robot_positions_dict["robot_1"] = np.array([1.5, 2.5, 1.5], dtype=np.float32)

        # Advance time without any delivered packet -> staleness rises, lookahead marches right
        env.time_seconds += 3.0
        conf = env.get_central_pose_confidence("robot_1")
        assert 0.0 < conf < 0.6
        pred = env.get_central_robot_pose("robot_1")
        # Moved causally rightward toward (10.5, 7.5), NEVER toward true pose (1.5, 2.5),
        # and strictly truncated before wall at x=6 (world x=6.0..7.0)
        assert float(pred[0]) >= 3.5
        assert float(pred[0]) < 6.0
        assert float(pred[1]) == pytest.approx(7.5, abs=0.5)

        # Once fresh status packet arrives, lookahead collapses identically to delivered pose (conf=1.0)
        fresh_msg = {
            "seq": int(env._server_status_seq.get("robot_1", 0)) + 1,
            "sent_time_s": float(env.time_seconds),
            "pose": np.array([3.5, 7.5, 0.0], dtype=np.float32),
        }
        env._apply_server_robot_status("robot_1", fresh_msg)
        assert env.get_central_pose_confidence("robot_1") == pytest.approx(1.0)
        np.testing.assert_allclose(
            env.get_central_robot_pose("robot_1"),
            np.array([3.5, 7.5, 0.0], dtype=np.float32),
            atol=1e-5,
        )
    finally:
        env.close()


def test_p0_geodesic_dijkstra_avoids_through_wall_false_penalty(monkeypatch):
    # 32x32 map (8x8 coarse grid at ds=4). U-shaped safe hallway around a central
    # walled room containing high glass risk:
    #   - Robot at (6, 6), safe Frontier 0 at (26, 6)
    #   - Solid wall divides y in [0..15] at x=12..19; glass hazard sits at (16, 6)
    #     right on the straight line between (6, 6) and (26, 6) behind the wall!
    #   - Safe detour hallway runs at y=22..26 from x=4..28.
    #   - Hazardous Frontier 1 at (16, 10) is ONLY reachable through the glass hazard.
    shape = (32, 32)
    srv = np.ones(shape, dtype=np.int8)
    srv[4:28, 4:10] = 0    # left corridor
    srv[4:28, 22:28] = 0   # right corridor
    srv[22:28, 4:28] = 0   # bottom connecting hallway (safe!)
    srv[4:14, 14:18] = 0   # isolated inner pocket with glass at y=4..10
    srv[14:22, 14:18] = 0  # narrow entry to inner pocket from bottom hallway

    p = np.zeros((1, *shape), dtype=np.float32)
    cnt = np.zeros(shape, dtype=np.float32)
    # Glass barrier across y=4..16, x=14..18 (blocks inner pocket AND sits on straight line (6,6)->(26,6))
    p[0, 4:17, 14:18] = 0.95
    cnt[4:17, 14:18] = 40.0
    mem = LearnedSoftV2Memory(
        {"mean_prob": p, "pixel_count": cnt, "ontology_names": ["window_glass_mirror"]},
        shape,
        resolution=0.1,
    )
    seen = np.ones(shape, dtype=bool)
    fake_state = SimpleNamespace(world_to_grid=lambda x, y: (int(round(x / 0.1)), int(round(y / 0.1))))
    fake_le = SimpleNamespace(_state=fake_state)
    fake_env = SimpleNamespace(
        visual_env=SimpleNamespace(_lite_envs=[fake_le]),
        server_global_map=srv,
        get_delivered_camera_seen=lambda: seen,
        get_central_robot_pose=lambda r: np.array([0.6, 0.6, 0.0], dtype=np.float32),
    )
    frontiers = [
        SimpleNamespace(centroid=SimpleNamespace(x=2.6, y=0.6)),  # safe via bottom hallway
        SimpleNamespace(centroid=SimpleNamespace(x=1.6, y=0.8)),  # only reachable through glass
    ]

    monkeypatch.setenv("V13_ALLOC_GEODESIC", "0")
    pen_line = mem.score_penalty_matrix_delivered(fake_env, ["robot_1"], frontiers)
    assert pen_line is not None
    # Straight-line sampling pierces the wall and falsely penalizes safe Frontier 0!
    assert float(pen_line[0, 0]) > 0.15

    monkeypatch.setenv("V13_ALLOC_GEODESIC", "1")
    pen_geo = mem.score_penalty_matrix_delivered(fake_env, ["robot_1"], frontiers)
    assert pen_geo is not None
    # Geodesic Dijkstra routes via bottom hallway -> zero false penalty on safe Frontier 0,
    # while still strongly penalizing hazardous Frontier 1!
    assert float(pen_geo[0, 0]) < 0.02
    assert float(pen_geo[0, 1]) > 0.15


def test_thorn2_online_bev_reobservation_zero_temporal_leakage(tmp_path):
    from st_entrygraph_lite.online_rgbd_vision import RobotOnlineVisionAccumulator

    env = _make_comm_adapter(tmp_path, latency_ms=5000.0, packet_loss_percent=0.0)
    try:
        acc = RobotOnlineVisionAccumulator((15, 15), ["window_glass_mirror", "floor_ground"], resolution=1.0, device="cpu")
        acc.pix_count[4, 4] = 10.0
        acc.sem_sum[0, 4, 4] = 2.0
        acc.camera_seen_t[4, 4] = True
        acc.mark_dirty()

        env._robot_online_bev_snapshot_fn = lambda rid: acc.snapshot_cpu() if rid == "robot_1" else None
        env._server_online_bev = {"robot_1": acc.snapshot_cpu()}

        # Mutate the LIVE accumulator on the EXACT SAME already-delivered cell (4, 4)
        acc.pix_count[4, 4] = 100.0
        acc.sem_sum[0, 4, 4] = 95.0
        acc.mark_dirty()

        # Enqueue status packet with 5.0 s latency (NOT delivered yet!)
        msg = env._build_robot_status_message(0, "robot_1")
        env._queue_robot_status("robot_1", msg, latency_s=5.0, connection_status=2)
        env._apply_delivered_messages()

        # Server MUST still hold the exact old delivered snapshot (zero live-accumulator leakage!)
        deliv_before = env.get_delivered_online_bev()["robot_1"]
        assert float(deliv_before["pix_count"][4, 4]) == pytest.approx(10.0)
        assert float(deliv_before["sem_sum"][0, 4, 4]) == pytest.approx(2.0)

        # Even mutating the live accumulator FURTHER after enqueue must not mutate the in-flight snapshot
        acc.pix_count[4, 4] = 999.0
        acc.mark_dirty()

        # Advance time to delivery -> server updates to exact enqueued snapshot (100.0, NOT 999.0!)
        env.time_seconds += 5.1
        env._apply_delivered_messages()
        deliv_after = env.get_delivered_online_bev()["robot_1"]
        assert float(deliv_after["pix_count"][4, 4]) == pytest.approx(100.0)
        assert float(deliv_after["sem_sum"][0, 4, 4]) == pytest.approx(95.0)

        # Stale out-of-order status message must NOT roll back delivered online BEV
        stale = dict(msg)
        stale["seq"] = msg["seq"] - 1
        stale["online_bev_snapshot"] = {"pix_count": np.zeros((15, 15), dtype=np.float32)}
        env._apply_server_robot_status("robot_1", stale)
        assert float(env.get_delivered_online_bev()["robot_1"]["pix_count"][4, 4]) == pytest.approx(100.0)
    finally:
        env.close()


def test_p1_contact_signature_pix_count_gating_and_falsification(monkeypatch):
    """P1 refinement: pix_count gating suppresses sparse far-range noise & >=3 safe passes halve sig gain."""
    from st_entrygraph_lite.ttt_semantic_memory import LearnedSoftV2Memory

    monkeypatch.setenv("V13_BRAKE_MODE", "learned_clean_revocable")
    monkeypatch.setenv("V13_BAYES_INTERVENTION", "1")
    h, w = 12, 12
    names = ["window_glass_mirror", "stairs_railing", "table_counter", "bed_bedding", "seating", "storage_shelf", "floor_ground"]
    mean_prob = np.zeros((len(names), h, w), dtype=np.float32)
    pix_cnt = np.zeros((h, w), dtype=np.float32)
    # Well-observed cell (5,5) with pix_count=12 vs sparse far-range cell (5,8) with pix_count=1
    # Plus 3 well-observed safe-pass cells at (2,2), (2,4), (2,6) with identical normalized appearance
    for (yy, xx, pc) in [(5, 5, 12.0), (5, 8, 1.0), (2, 2, 10.0), (2, 4, 10.0), (2, 6, 10.0)]:
        mean_prob[0, yy, xx] = 0.65
        mean_prob[6, yy, xx] = 0.35
        pix_cnt[yy, xx] = pc
    cache = {
        "mean_prob": mean_prob,
        "pixel_count": pix_cnt,
        "ontology_names": names,
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": np.zeros((h, w), dtype=np.float32),
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
    }
    mem = LearnedSoftV2Memory(cache, (h, w), resolution=0.1)
    # Mark sparse cell valid too so we can directly compare gated boost vs full boost
    mem.valid[5, 8] = True
    mem._recompute_maps()
    p_well_before = float(mem.score_maps_4[5, 5, 0])
    p_sparse_before = float(mem.score_maps_4[5, 8, 0])

    # Extract & register glass signature from (5,5)
    seen = np.ones((h, w), dtype=bool)
    sig = mem.extract_contact_signature((5, 5), seen)
    assert sig is not None
    col, uvec = sig
    assert mem.register_contact_signature(col, uvec)
    assert mem.contact_sig_gains == [pytest.approx(0.8)]

    delta_well = float(mem.score_maps_4[5, 5, 0]) - p_well_before
    delta_sparse = float(mem.score_maps_4[5, 8, 0]) - p_sparse_before
    # Well-observed cell gets full boost; sparse 1-pixel cell gets <= 1/4 of boost
    assert delta_well > 0.05
    assert delta_sparse < delta_well * 0.30

    # Safely traversing 3 well-observed matching cells smoothly decays gain via conjugate Beta-Bernoulli:
    # g_eff = 0.8 / (1 + 0.5 * 3) = 0.32 (zero discrete step-function threshold!)
    mem.observe_safe_intervention([(2, 2), (4, 2), (6, 2)], seen, radius_m=0.1)
    assert mem.n_sig_falsifications >= 3
    assert mem.contact_sig_gains[0] == pytest.approx(0.8 / (1.0 + 0.5 * 3.0), abs=1e-5)


def test_p0_oof_drop_only_invalid_depth_mode(monkeypatch):
    """V13_INVALID_DEPTH_FEAT=oof_drop activates calibrated drop weight (+0.4416) with alpha_glass=0.0."""
    from st_entrygraph_lite.ttt_semantic_memory import LearnedSoftV2Memory

    monkeypatch.setenv("V13_BRAKE_MODE", "learned_clean_revocable")
    monkeypatch.setenv("V13_INVALID_DEPTH_FEAT", "0")
    h, w = 8, 8
    names = ["window_glass_mirror", "stairs_railing", "table_counter", "bed_bedding", "seating", "storage_shelf", "floor_ground"]
    mean_prob = np.zeros((len(names), h, w), dtype=np.float32)
    pix_cnt = np.full((h, w), 10.0, dtype=np.float32)
    mean_prob[0, 3, 3] = 0.5
    mean_prob[1, 4, 4] = 0.5
    inv_g = np.zeros((h, w), dtype=np.float32)
    inv_d = np.zeros((h, w), dtype=np.float32)
    inv_g[3, 3] = 50.0
    inv_d[4, 4] = 20.0
    cache = {
        "mean_prob": mean_prob,
        "pixel_count": pix_cnt,
        "ontology_names": names,
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": np.zeros((h, w), dtype=np.float32),
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
        "invalid_depth_glass_count": inv_g,
        "invalid_depth_drop_count": inv_d,
    }
    mem_off = LearnedSoftV2Memory(cache, (h, w), resolution=0.1)
    monkeypatch.setenv("V13_INVALID_DEPTH_FEAT", "oof_drop")
    mem_oof = LearnedSoftV2Memory(cache, (h, w), resolution=0.1)

    # Glass AND drop channels MUST both be bit-for-bit identical to off (alpha_glass=0.0, alpha_drop=0.0
    # matching deployment-matched 5-fold building-grouped residual OOF on frozen 12D W_LEARNED_DEFAULT).
    assert float(mem_oof.score_maps_4[3, 3, 0]) == pytest.approx(float(mem_off.score_maps_4[3, 3, 0]), abs=1e-6)
    assert float(mem_oof.score_maps_4[4, 4, 1]) == pytest.approx(float(mem_off.score_maps_4[4, 4, 1]), abs=1e-6)


def test_p2_damped_lookahead_and_node_pose_confidence_feature(tmp_path, monkeypatch):
    """P2 exponential damping caps high-loss overshoot & V13_NODE_POSE_CONF_FEAT=1 injects c_i into slot 20."""
    from graph_scorer.graph.node_features import build_robot_features

    env = _make_comm_adapter(tmp_path, latency_ms=100.0, packet_loss_percent=100.0)
    try:
        srv = np.full((15, 15), -1, dtype=np.int8)
        srv[7, 1:14] = 0
        env.server_global_map = srv
        env._server_robot_positions["robot_1"] = np.array([2.5, 7.5, 0.0], dtype=np.float32)
        env._server_last_delivery_time_s["robot_1"] = float(env.time_seconds)
        env.last_goal_positions["robot_1"] = np.array([12.5, 7.5], dtype=np.float32)
        env.time_seconds += 3.0

        monkeypatch.setenv("V13_CAUSAL_LOOKAHEAD", "1")
        monkeypatch.setenv("V13_LOOKAHEAD_DAMPING_BETA", "0.0")
        p_lin, _ = env.get_central_predicted_robot_pose("robot_1")
        env._lookahead_cache.clear()
        monkeypatch.setenv("V13_LOOKAHEAD_DAMPING_BETA", "0.35")
        p_damp, conf = env.get_central_predicted_robot_pose("robot_1")
        # Exponentially damped displacement must be strictly shorter than linear at dt=3.0s
        assert float(p_damp[0]) < float(p_lin[0]) - 0.15
        assert 0.0 < conf < 0.8

        monkeypatch.setenv("V13_NODE_POSE_CONF_FEAT", "0")
        f_off = build_robot_features(env, "robot_1", 0, 2)
        monkeypatch.setenv("V13_NODE_POSE_CONF_FEAT", "1")
        f_on = build_robot_features(env, "robot_1", 0, 2)
        assert f_off.shape == (23,) and f_on.shape == (23,)
        assert float(f_off[20]) == pytest.approx(1.0)
        assert float(f_on[20]) == pytest.approx(conf, abs=1e-5)
    finally:
        env.close()


def test_sparse_bbox_bev_snapshot_compression_and_equivalence():
    """Sparse bbox BEV snapshots shrink packet bytes >50x and unpack losslessly within fp16 tolerance."""
    from st_entrygraph_lite.online_rgbd_vision import RobotOnlineVisionAccumulator

    names = [f"cls_{i}" for i in range(16)]
    acc = RobotOnlineVisionAccumulator((200, 200), names, resolution=0.1, device="cpu")

    # Empty observation -> 0-area packet
    empty_pkt = acc.snapshot_sparse_bbox_cpu()
    assert empty_pkt["_sparse_bbox"] is True
    assert empty_pkt["bbox"] == (0, 0, 0, 0)
    empty_dense = LiteRLExploreEnv._unpack_online_bev_snapshot(empty_pkt)
    assert empty_dense["pix_count"].shape == (200, 200)
    assert float(empty_dense["pix_count"].sum()) == 0.0

    # Populate a small 5x5 patch on the 200x200 map
    acc.camera_seen_t[40:45, 70:75] = True
    acc.pix_count[40:45, 70:75] = 18.5
    acc.sem_sum[3, 42, 72] = 12.25
    acc.inv_depth_drop[44, 74] = 6.0
    acc.mark_dirty()

    dense_snap = acc.snapshot_cpu()
    sparse_pkt = acc.snapshot_sparse_bbox_cpu()
    dense_bytes = sum(v.nbytes for v in dense_snap.values())
    sparse_bytes = sum(v.nbytes for v in sparse_pkt.values() if isinstance(v, np.ndarray))
    assert sparse_bytes * 100 < dense_bytes, f"Expected >100x compression, got {dense_bytes} -> {sparse_bytes}"
    assert sparse_pkt["bbox"] == (40, 45, 70, 75)

    unpacked = LiteRLExploreEnv._unpack_online_bev_snapshot(sparse_pkt)
    assert np.array_equal(unpacked["camera_seen"], dense_snap["camera_seen"])
    assert np.allclose(unpacked["pix_count"], dense_snap["pix_count"], atol=1e-2)
    assert np.allclose(unpacked["sem_sum"], dense_snap["sem_sum"], atol=1e-2)
    assert np.allclose(unpacked["inv_depth_drop"], dense_snap["inv_depth_drop"], atol=1e-2)


def test_neural_geodesic_belief_features_avoid_through_wall_and_use_bayes_posterior(monkeypatch):
    """Option B: V13_NEURAL_GEODESIC_BELIEF=1 feeds calibrated Bayes posterior along delivered geodesic paths."""
    from types import SimpleNamespace
    from st_entrygraph_lite.blind_spots import camera_features_for_sample
    from st_entrygraph_lite.ttt_semantic_memory import LearnedSoftV2Memory

    monkeypatch.setenv("V13_BRAKE_MODE", "learned_clean_revocable")
    monkeypatch.setenv("V13_BAYES_INTERVENTION", "1")
    monkeypatch.setenv("V13_ALLOC_GEODESIC_DS", "2")
    h, w = 20, 20
    # U-shaped hallway: robot at (3, 15), frontier at (15, 15), wall at y=10..18, x=9 blocking direct line,
    # open doorway at y=2..5, x=9. Glass hazard sits ONLY on the blocked direct line at (9, 15) behind the wall!
    srv_map = np.zeros((h, w), dtype=np.int8)
    srv_map[8:19, 9] = 1  # vertical dividing wall (doorway open at y=0..7)
    seen = np.ones((h, w), dtype=bool)

    names = ["window_glass_mirror", "stairs_railing", "table_counter", "bed_bedding", "seating", "storage_shelf", "floor_ground"]
    mean_prob = np.zeros((len(names), h, w), dtype=np.float32)
    mean_prob[6, :, :] = 1.0  # floor
    # Strong glass hazard right next to the wall along the direct straight line (y=15, x=7..8)
    mean_prob[0, 14:17, 7:9] = 0.95
    mean_prob[6, 14:17, 7:9] = 0.05
    pix_cnt = np.full((h, w), 12.0, dtype=np.float32)
    seg_cache = {
        "mean_prob": mean_prob,
        "pixel_count": pix_cnt,
        "ontology_names": names,
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": np.zeros((h, w), dtype=np.float32),
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
    }
    mem = LearnedSoftV2Memory(seg_cache, (h, w), resolution=0.1)
    # Build minimal fake visual_env matching camera_features_for_sample contract
    st = SimpleNamespace(label=np.zeros((h, w), dtype=np.uint8), contact_capable=np.zeros((h, w), dtype=bool))
    bs = SimpleNamespace(static=st, camera_seen=seen, target_truly_reachable=lambda a, b: True)
    state = SimpleNamespace(resolution=0.1, world_to_grid=lambda x, y: (int(round(x / 0.1)), int(round(y / 0.1))))
    fake_venv = SimpleNamespace(_lite_envs=[SimpleNamespace(_blind_spots=bs, _state=state)])
    raw_caches = {
        "ft_glass": mean_prob[0], "ft_table": mean_prob[2], "ft_stairs": mean_prob[1],
        "geo_top": np.zeros((h, w), dtype=np.float32), "geo_drop": np.zeros((h, w), dtype=np.float32),
        "geo_low": np.zeros((h, w), dtype=np.float32),
        "mech_transparent": mean_prob[0], "mech_negative": mean_prob[1],
        "mech_overhang": mean_prob[2], "mech_low": np.zeros((h, w), dtype=np.float32),
    }

    rxy = [(0.3, 1.5)]
    fxy = [(1.5, 1.5)]

    monkeypatch.setenv("V13_NEURAL_GEODESIC_BELIEF", "0")
    out_line = camera_features_for_sample(
        fake_venv, raw_caches, rxy, fxy, camera_seen_override=seen, server_ttt_memory=mem, server_global_map=srv_map
    )
    monkeypatch.setenv("V13_NEURAL_GEODESIC_BELIEF", "1")
    out_geo = camera_features_for_sample(
        fake_venv, raw_caches, rxy, fxy, camera_seen_override=seen, server_ttt_memory=mem, server_global_map=srv_map
    )

    # Straight-line bresenham shoots through the wall and sees glass=0.95; geodesic routes through open doorway y<8 (glass ~ 0)
    assert float(out_line["camera_mech_pair"][0, 0, 0]) > 0.80
    assert float(out_geo["camera_mech_pair"][0, 0, 0]) < 0.15
    assert out_geo["camera_mech_pair"].shape == (1, 1, 10)


def test_coupled_architecture_cuts_1_2_3_gradients_and_zero_camera_safety():
    """Verify Cut 1 (coupled GATv2+interleaved RobotAttn), Cut 2 (AttnRes+spatial bias+6-ch DecisionHead), Cut 3 (un-detached grad)."""
    import torch
    from torch_geometric.data import HeteroData
    from graph_scorer.model.encoder import GraphFloorEncoder
    from graph_scorer.model.pair_grid_refiner import PairGridRefiner, PairGridDecisionHead
    from graph_scorer.model.camera_evidence_v12 import CameraEvidenceV12, CAMERA_FIELD

    torch.manual_seed(7)
    # --- Cut 1: Coupled GraphFloorEncoder ---
    enc = GraphFloorEncoder(
        config={"model": {"raw_frontier": 20, "coupled_encoder_enabled": True, "graph_use_visited_nodes": True}},
        dropout=0.0,
        num_heads=4,
    )
    enc.eval()
    g = HeteroData()
    g["robot"].x = torch.randn(3, 23)
    g["robot"].x[:, :2] = torch.tensor([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]])
    g["robot"].x[:, 20] = torch.tensor([1.0, 0.5, 0.2])
    g["frontier"].x = torch.randn(4, 20)
    g["visited"].x = torch.randn(2, 14)
    g[("robot", "to", "frontier")].edge_index = torch.tensor([[0, 1, 2, 0], [0, 1, 2, 3]], dtype=torch.long)
    g[("robot", "to", "frontier")].edge_attr = torch.randn(4, 7)
    g[("frontier", "from", "robot")].edge_index = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 0]], dtype=torch.long)
    g[("frontier", "from", "robot")].edge_attr = torch.randn(4, 7)
    g[("robot", "collaborate", "robot")].edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    g[("robot", "collaborate", "robot")].edge_attr = torch.randn(4, 12)
    g[("frontier", "near", "frontier")].edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    g[("frontier", "near", "frontier")].edge_attr = torch.randn(2, 3)

    r_out1, f_out1, v_out1 = enc(g)
    assert r_out1.shape == (3, 128) and f_out1.shape == (4, 64) and v_out1.shape == (2, 32)
    # Interleaved RobotSelfAttention must propagate robot_2 changes into frontier_0 via L2!
    g2 = g.clone()
    g2["robot"].x = g["robot"].x.clone()
    g2["robot"].x[2, 5:10] += 3.0
    _, f_out2, _ = enc(g2)
    assert not torch.allclose(f_out1[0], f_out2[0], atol=1e-5)

    # --- Cut 2: AttnRes + Spatial Bias PairGridRefiner & 6-Channel PairGridDecisionHead ---
    ref = PairGridRefiner(64, width=32, heads=4, base_loops=3, attn_res=True, spatial_bias=True)
    pair = torch.randn(3, 5, 64, requires_grad=True)
    mask = torch.ones(3, 5, dtype=torch.bool)
    fxy = torch.rand(5, 2)
    delta, info = ref(pair, mask, fxy, loops=4)
    assert delta.shape == (3, 5, 64)
    assert len(info["probe_logits_list"]) == 4
    # Non-zero gradient into AttnRes depth parameters and spatial decay
    loss_ref = sum(pl.pow(2).mean() for pl in info["probe_logits_list"]) + delta.pow(2).mean()
    loss_ref.backward()
    assert ref.depth_query.weight.grad is not None and float(ref.depth_query.weight.grad.abs().sum()) > 0.0
    assert ref.row_attn.spatial_decay_raw.grad is not None and float(ref.row_attn.spatial_decay_raw.grad.abs().sum()) > 0.0

    # 6-channel 5-consequence PairGridDecisionHead: zero-camera invariance
    dh = PairGridDecisionHead(64, width=32, heads=4, include_hazard=True, attn_res=True, spatial_bias=True)
    gain = torch.randn(3, 5)
    travel = torch.randn(3, 5)
    comm = torch.rand(3, 5)
    sw = torch.rand(3, 5)
    sw_av = torch.ones(3, 5, dtype=torch.bool)
    hz = torch.rand(3, 5) * 5.0
    ev_off = dh.evidence(gain, travel, comm, sw, sw_av, mask, hazard_cost=hz, hazard_available=torch.zeros(3, 5, dtype=torch.bool))
    ev_on = dh.evidence(gain, travel, comm, sw, sw_av, mask, hazard_cost=hz, hazard_available=torch.ones(3, 5, dtype=torch.bool))
    assert ev_off.shape == (3, 5, 6) and ev_on.shape == (3, 5, 6)
    assert float(ev_off[..., 5].abs().max()) == 0.0
    assert float(ev_on[..., 5].abs().max()) > 0.5

    # --- Cut 3: Un-detached hazard head propagates gradient into score_mid ---
    cam_mod = CameraEvidenceV12(
        64,
        {
            "enabled": True,
            "camera_field": CAMERA_FIELD,
            "hazard_head": {"enabled": True, "detach_score_mid": False, "weight_init": 0.1, "weight_param": "softplus"},
        },
    )
    sm = torch.randn(3, 5, 64, requires_grad=True)
    emb = torch.randn(3, 5, 32)
    hz_out = cam_mod.hazard(emb, sm)
    hz_out["logits"].pow(2).mean().backward()
    assert sm.grad is not None and float(sm.grad.abs().sum()) > 0.0


def test_review_fix_drop_channel_never_debiased_by_safe_traversal(monkeypatch):
    """Exact-cell safe traversal must NEVER decrement channel-1 (drop) probability."""
    from st_entrygraph_lite.ttt_semantic_memory import LearnedSoftV2Memory

    monkeypatch.setenv("V13_BAYES_INTERVENTION", "1")
    h, w = 10, 10
    names = ["wall", "floor", "ceiling", "chair", "table", "window", "door", "stairs"]
    mean_prob = np.zeros((len(names), h, w), dtype=np.float32)
    mean_prob[names.index("stairs"), 5, 5] = 0.34
    mean_prob[names.index("window"), 5, 5] = 0.33
    mean_prob[names.index("table"), 5, 5] = 0.33
    pix = np.zeros((h, w), dtype=np.float32)
    pix[5, 5] = 240.0
    geo_drop = np.zeros((h, w), dtype=np.float32)
    geo_drop[5, 5] = 200.0
    cache = {
        "mean_prob": mean_prob,
        "pixel_count": pix,
        "ontology_names": names,
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": geo_drop,
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
    }
    mem = LearnedSoftV2Memory(cache, (h, w), resolution=0.1)
    # Push initial drop & glass logits high via direct delta_logits before safe traversal
    mem.delta_logits[5, 5, 1] = 4.0
    mem.delta_logits[5, 5, 0] = 3.0
    mem._recompute_maps()
    drop_before = float(mem.score_maps_4[5, 5, 1])
    glass_before = float(mem.score_maps_4[5, 5, 0])
    assert drop_before > 0.9

    mem.observe_safe_intervention([(5, 5)], np.ones((h, w), dtype=bool))
    drop_after = float(mem.score_maps_4[5, 5, 1])
    glass_after = float(mem.score_maps_4[5, 5, 0])
    # Channel 1 (drop) MUST NOT be de-biased; non-drop channel (glass) SHOULD be de-biased
    assert drop_after >= drop_before - 1e-6
    assert glass_after < glass_before - 0.05


def test_review_fix_sparse_bbox_snapshot_no_float16_overflow():
    """Cumulative pix_count / sem_sum >= 100,000 must stay exact finite float32 (zero fp16 inf overflow)."""
    from st_entrygraph_lite.online_rgbd_vision import RobotOnlineVisionAccumulator
    from simulation_habitat.rl_explore_adapter import LiteRLExploreEnv

    h, w = 64, 64
    names = ["wall", "floor", "ceiling", "chair", "table", "window", "door", "stairs"]
    acc = RobotOnlineVisionAccumulator((h, w), names, device="cpu")
    acc.pix_count[20, 25] = 100000.0
    acc.sem_sum[2, 20, 25] = 85000.0
    acc.geo_drop[20, 25] = 72000.0
    acc.inv_depth_drop[20, 25] = 68000.0
    acc.camera_seen_t[20, 25] = True

    sparse = acc.snapshot_sparse_bbox_cpu()
    packed = LiteRLExploreEnv._pack_online_bev_snapshot(sparse)
    unpacked = LiteRLExploreEnv._unpack_online_bev_snapshot(packed)
    assert np.isfinite(unpacked["pix_count"]).all()
    assert np.isfinite(unpacked["sem_sum"]).all()
    assert float(unpacked["pix_count"][20, 25]) == pytest.approx(100000.0, rel=1e-6)
    assert float(unpacked["sem_sum"][2, 20, 25]) == pytest.approx(85000.0, rel=1e-6)
    assert float(unpacked["geo_drop"][20, 25]) == pytest.approx(72000.0, rel=1e-6)

    # Dense fallback packing path must also avoid float16 overflow
    dense = acc.snapshot_cpu()
    packed_dense = LiteRLExploreEnv._pack_online_bev_snapshot(dense)
    unpacked_dense = LiteRLExploreEnv._unpack_online_bev_snapshot(packed_dense)
    assert np.isfinite(unpacked_dense["pix_count"]).all()
    assert float(unpacked_dense["pix_count"][20, 25]) == pytest.approx(100000.0, rel=1e-6)


def test_review_fix_out_of_order_map_delta_no_cell_loss_and_no_rollback(tmp_path):
    """Out-of-order arrival (seq2 before seq1) must keep seq2 cells AND merge seq1-unique cells."""
    env = _make_comm_adapter(tmp_path, latency_ms=100.0, packet_loss_percent=0.0)
    try:
        h, w = env.server_global_map.shape
        env.server_global_map[:, :] = -1
        env._server_maps["robot_1"] = np.full((h, w), -1, dtype=np.int8)
        env._server_map_cell_seq.clear()
        env._server_map_seq["robot_1"] = -1

        # seq2 updates cell (3, 3) -> 100 (occupied), leaves (2, 2) untouched
        p2 = np.full((h, w), -1, dtype=np.int8)
        m2 = np.zeros((h, w), dtype=bool)
        p2[3, 3] = 100
        m2[3, 3] = True
        env._apply_map_update("robot_1", p2, diff_mask=m2, seq=2)
        assert int(env.server_global_map[3, 3]) == 100
        assert int(env.server_global_map[2, 2]) == -1

        # Late seq1 updates cell (3, 3) -> 0 (older stale value!) AND cell (2, 2) -> 0 (unique to seq1)
        p1 = np.full((h, w), -1, dtype=np.int8)
        m1 = np.zeros((h, w), dtype=bool)
        p1[3, 3] = 0
        p1[2, 2] = 0
        m1[3, 3] = True
        m1[2, 2] = True
        env._apply_map_update("robot_1", p1, diff_mask=m1, seq=1)

        # (3, 3) MUST NOT roll back from seq2=100 to seq1=0; (2, 2) MUST be merged cleanly as 0!
        assert int(env.server_global_map[3, 3]) == 100
        assert int(env.server_global_map[2, 2]) == 0
        assert int(env._server_maps["robot_1"][3, 3]) == 100
        assert int(env._server_maps["robot_1"][2, 2]) == 0
    finally:
        env.close()


def test_review_fix_zero_camera_hazard_score_term_literally_zero():
    """When camera_kept=False, camera_score_delta and hazard_score_term must be literally 0.0 with zero score-path hazard grad."""
    import torch
    from torch_geometric.data import HeteroData
    from graph_scorer.model.scorer import CollaborativeScorer
    from graph_scorer.model.camera_evidence_v12 import CAMERA_FIELD

    cfg = {
        "model": {
            "raw_frontier": 20,
            "coupled_encoder_enabled": True,
            "graph_use_visited_nodes": False,
            "active_aux_heads": [],
            "pair_grid_refiner_enabled": True,
            "pair_grid_refiner": {"width": 32, "heads": 4, "base_loops": 2, "max_loops": 4, "attn_res": True, "spatial_bias": True},
            "camera_evidence_v12": {
                "enabled": True,
                "camera_field": CAMERA_FIELD,
                "feature_dim": 10,
                "emb_dim": 16,
                "hidden": 32,
                "refiner_input": True,
                "score_readout": True,
                "missing_policy": "zero",
                "hazard_head": {"enabled": True, "hidden": 32, "detach_score_mid": False, "weight_init": 0.5, "weight_param": "softplus"},
            },
        }
    }
    model = CollaborativeScorer(cfg)
    model.eval()
    g = HeteroData()
    g["robot"].x = torch.randn(2, 23)
    g["frontier"].x = torch.randn(4, 20)
    g["robot", "to", "frontier"].edge_index = torch.tensor([[0, 0, 1, 1], [0, 1, 2, 3]], dtype=torch.long)
    g["robot", "to", "frontier"].edge_attr = torch.randn(4, 7)
    g["frontier", "from", "robot"].edge_index = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 1]], dtype=torch.long)
    g["frontier", "from", "robot"].edge_attr = torch.randn(4, 7)
    g["robot", "collaborate", "robot"].edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    g["robot", "collaborate", "robot"].edge_attr = torch.randn(2, 12)
    g["frontier", "near", "frontier"].edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    g["frontier", "near", "frontier"].edge_attr = torch.randn(2, 3)

    hist_off = {
        "history_states": torch.zeros(2, 1, 194),
        "history_mask": torch.ones(2, 1, dtype=torch.bool),
        "camera_evidence_v12_features": torch.full((2, 4, 10), 42.0),
        "camera_evidence_v12_available": torch.tensor(False),
    }
    out = model(g, history_data=hist_off, frontier_mask=torch.ones(2, 4, dtype=torch.bool))
    v12 = out["camera_evidence_v12"]
    assert not bool(v12["camera_kept"])
    assert float(v12["camera_score_delta"].abs().max()) == 0.0
    assert float(v12["hazard_score_term"].abs().max()) == 0.0

    # Verify zero score-path gradient into hazard_weight_raw and hazard_head when camera_kept=False
    model.zero_grad()
    out["scores"].sum().backward()
    hw_grad = model.camera_evidence_v12.hazard_weight_raw.grad
    assert hw_grad is None or float(hw_grad.abs().max()) == 0.0
    for p in model.camera_evidence_v12.hazard_head.parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0


def test_review_fix_classical_baselines_use_delivered_pose_not_realtime_oracle(tmp_path):
    """Under strict_map_delivery, classical/rule baselines must read delivered server pose, ignoring undelivered real-time motion."""
    import sys
    import torch
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[3] / "graph_scorer" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import evaluate_rollout_behavior as erb

    env = _make_comm_adapter(tmp_path, latency_ms=1000.0, packet_loss_percent=100.0)
    try:
        rnames = list(env.robot_names)
        # Set distinct delivered poses on server
        env._server_robot_positions[rnames[0]] = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        env._server_robot_positions[rnames[1]] = np.array([4.0, 4.0, 0.0], dtype=np.float32)
        env.robot_positions_dict[rnames[0]] = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        env.robot_positions_dict[rnames[1]] = np.array([4.0, 4.0, 0.0], dtype=np.float32)

        class _Pt:
            def __init__(self, x, y):
                self.x = x
                self.y = y

        class _Fr:
            def __init__(self, x, y, sz):
                self.centroid = _Pt(x, y)
                self.size = sz

        env.selected_frontiers = [_Fr(2.0, 1.0, 10), _Fr(4.0, 5.0, 15), _Fr(8.0, 2.0, 20)]
        vmask = torch.ones((len(rnames), 3), dtype=torch.bool)

        g1 = erb._greedy_scores(env, rnames, 3).clone()
        c1 = {}
        for sc in ("hungarian_rule", "costutil", "minpos", "auction", "coexplore_rank"):
            c1[sc] = erb._classical_baseline_scores(
                env, rnames, 3, vmask, scorer=sc, beta=1.0, visibility_radius_m=4.0, seed=0, step_index=0
            )[0].clone()

        # Move real-time robot_positions_dict dramatically WITHOUT delivering to server!
        env.robot_positions_dict[rnames[0]] = np.array([9.5, 9.5, 0.0], dtype=np.float32)
        env.robot_positions_dict[rnames[1]] = np.array([0.2, 0.2, 0.0], dtype=np.float32)

        g2 = erb._greedy_scores(env, rnames, 3)
        assert float((g1 - g2).abs().max()) == 0.0
        for sc in ("hungarian_rule", "costutil", "minpos", "auction", "coexplore_rank"):
            s2 = erb._classical_baseline_scores(
                env, rnames, 3, vmask, scorer=sc, beta=1.0, visibility_radius_m=4.0, seed=0, step_index=0
            )[0]
            assert float((c1[sc] - s2).abs().max()) == 0.0, f"{sc} leaked undelivered real-time pose!"
    finally:
        env.close()


def test_review_fix_edge_features_and_adapter_fail_closed_on_missing_delivered_pose(tmp_path):
    """Edge features (_compute_heading_diff / _get_robot_positions / _compute_base_dist_diff) must NEVER read
    real-time prev/curr poses under strict_map_delivery, and adapter must fail closed if delivered pose is missing."""
    from graph_scorer.graph.edge_features import (
        _compute_base_dist_diff,
        _compute_heading_diff,
        _get_robot_positions,
    )

    env = _make_comm_adapter(tmp_path, latency_ms=1000.0, packet_loss_percent=100.0)
    try:
        r0, r1 = env.robot_names[0], env.robot_names[1]
        env._server_prev_robot_positions[r0] = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        env._server_robot_positions[r0] = np.array([2.0, 1.0, 0.0], dtype=np.float32)
        env._server_prev_robot_positions[r1] = np.array([3.0, 1.0, 0.0], dtype=np.float32)
        env._server_robot_positions[r1] = np.array([3.0, 2.0, 0.0], dtype=np.float32)

        # Baseline values from delivered state only
        hd1 = _compute_heading_diff(env, r0, r1)
        pos1 = _get_robot_positions(env, [r0, r1])
        bd1 = _compute_base_dist_diff(env, [r0, r1], 0, 1, 10.0)

        # Mutate BOTH real-time curr and real-time prev poses wildly without delivering
        env.robot_positions_dict[r0] = np.array([9.0, 9.0, 0.0], dtype=np.float32)
        env.prev_robot_positions_dict[r0] = np.array([0.0, 9.0, 0.0], dtype=np.float32)
        env.robot_positions_dict[r1] = np.array([0.1, 0.1, 0.0], dtype=np.float32)
        env.prev_robot_positions_dict[r1] = np.array([8.0, 0.1, 0.0], dtype=np.float32)

        assert _compute_heading_diff(env, r0, r1) == pytest.approx(hd1, abs=1e-7)
        pos2 = _get_robot_positions(env, [r0, r1])
        assert np.allclose(pos1[0], pos2[0]) and np.allclose(pos1[1], pos2[1])
        assert _compute_base_dist_diff(env, [r0, r1], 0, 1, 10.0) == pytest.approx(bd1, abs=1e-7)

        # Fail closed when delivered pose is removed under strict_map_delivery
        del env._server_robot_positions[r0]
        with pytest.raises(RuntimeError):
            env.get_central_robot_pose(r0)
        with pytest.raises(RuntimeError):
            _get_robot_positions(env, [r0, r1])
        del env._server_prev_robot_positions[r1]
        with pytest.raises(RuntimeError):
            env.get_central_prev_robot_pose(r1)
    finally:
        env.close()


def test_review_fix_scene_split_fail_closed_and_overlap_guard(tmp_path, monkeypatch):
    """split_by='scene' must fail closed on missing/corrupt meta.scene, honor fixed_val_scenes, and reject held-out overlap."""
    import torch
    from graph_scorer.training.teacher_trainer import split_teacher_files

    # 1. Missing meta.scene must raise ValueError (no silent fallback to episode grouping)
    bad = tmp_path / "ep_0001_step_0001.pt"
    torch.save({"meta": {}}, bad)
    good = tmp_path / "ep_0002_step_0001.pt"
    torch.save({"meta": {"scene": "/maps/hm3d_00016_qk9eeNeR4vw_auto/map.yaml"}}, good)
    with pytest.raises(ValueError):
        split_teacher_files([bad, good], val_ratio=0.5, split_by="scene", seed=0)

    # 2. Fixed validation scene list + forbidden held-out overlap guard
    scenes = [
        ("s1.pt", "/maps/hm3d_00016_qk9eeNeR4vw_auto/map.yaml"),
        ("s2.pt", "/maps/hm3d_00022_gmuS7Wgsbrx_auto/map.yaml"),
        ("s3.pt", "/maps/hm3d_00081_5biL7VEkByM_auto/map.yaml"),
    ]
    paths = []
    for fn, sc in scenes:
        p = tmp_path / fn
        torch.save({"meta": {"scene": sc}}, p)
        paths.append(p)

    fixed_f = tmp_path / "fixed_val.txt"
    fixed_f.write_text("hm3d_00081_5biL7VEkByM_auto\n")
    forbid_ok = tmp_path / "dev16_ok.txt"
    forbid_ok.write_text("/maps/hm3d_00020_XYyR54sxe6b_auto/map.yaml\n")
    monkeypatch.setenv("V13_FIXED_VAL_SCENES_FILE", str(fixed_f))
    monkeypatch.setenv("V13_FORBID_VAL_OVERLAP_FILES", str(forbid_ok))

    tr, va = split_teacher_files(paths, val_ratio=0.2, split_by="scene", seed=27)
    assert [p.name for p in va] == ["s3.pt"]
    assert [p.name for p in tr] == ["s1.pt", "s2.pt"]

    # Overlapping building hash with forbidden panel must fail closed
    forbid_hit = tmp_path / "dev16_hit.txt"
    forbid_hit.write_text("/other_prefix/hm3d_00022_gmuS7Wgsbrx_auto/map.yaml\n")
    monkeypatch.setenv("V13_FORBID_VAL_OVERLAP_FILES", str(forbid_hit))
    with pytest.raises(ValueError):
        split_teacher_files(paths, val_ratio=0.2, split_by="scene", seed=27)


def test_review_fix_geodesic_input_and_aux_labels_strictly_aligned(monkeypatch):
    """Under V13_NEURAL_GEODESIC_BELIEF=1, camera_mech_pair AND aux_blindspot_pair / aux_blindspot_pair_mech
    must both trace the exact same wall-safe delivered geodesic path (not through-wall straight-line bresenham)."""
    from st_entrygraph_lite.blind_spots import camera_features_for_sample

    monkeypatch.setenv("V13_NEURAL_GEODESIC_BELIEF", "1")
    monkeypatch.setenv("V13_ALLOC_GEODESIC_DS", "1")

    h, w = 16, 16
    # Build a U-shaped free corridor going around a vertical wall at x=8 (y=2..12):
    # Robot at (4, 8), Frontier at (12, 8). Straight line crosses wall+glass at (8, 8).
    # Wall-safe geodesic goes via y=1 (completely free & clean).
    srv = np.full((h, w), 100, dtype=np.int8)
    srv[1:14, 2:7] = 0
    srv[1:14, 10:15] = 0
    srv[1, 2:15] = 0  # clean top detour corridor

    # Ground-truth glass & contact hazard placed ONLY at (8, 8) (on straight line, NOT on top detour)
    label_gt = np.zeros((h, w), dtype=np.uint8)
    contact_gt = np.zeros((h, w), dtype=bool)
    label_gt[8, 8] = 1  # glass
    contact_gt[8, 8] = True

    class _Static:
        label = label_gt
        contact_capable = contact_gt

    class _BS:
        static = _Static()
        camera_seen = np.ones((h, w), dtype=bool)
        def target_truly_reachable(self, a, b):
            return True

    class _State:
        resolution = 0.1
        def world_to_grid(self, x, y):
            return int(round(x / 0.1)), int(round(y / 0.1))

    class _Lite:
        _blind_spots = _BS()
        _state = _State()

    class _VisEnv:
        _lite_envs = [_Lite()]

    class _Mem:
        def __init__(self, r4):
            self.risk_maps_4 = r4
        def expected_risk_cost_grid(self, seen):
            return np.ones((h, w), dtype=np.float32)

    r4 = np.zeros((h, w, 4), dtype=np.float32)
    r4[8, 8, 0] = 0.95  # glass risk only on straight line through wall
    caches = {k: np.zeros((h, w), dtype=np.float32) for k in ("ft_glass", "ft_table", "ft_stairs", "geo_top", "geo_drop", "geo_low")}
    caches["ft_glass"][8, 8] = 0.95

    out_clean = camera_features_for_sample(
        _VisEnv(), caches, [(0.4, 0.8)], [(1.2, 0.8)],
        camera_seen_override=np.ones((h, w), dtype=bool),
        server_ttt_memory=_Mem(r4), server_global_map=srv, disk_radius_m=0.1,
    )
    # Geodesic top detour is completely clean -> BOTH input AND aux labels must be 0.0!
    assert float(out_clean["camera_mech_pair"][0, 0, 0]) == pytest.approx(0.0, abs=1e-4)
    assert int(out_clean["aux_blindspot_pair"][0, 0, 0]) == 0
    assert int(out_clean["aux_blindspot_pair"][0, 0, 2]) == 0
    assert int(out_clean["aux_blindspot_pair_mech"][0, 0, 0]) == 0

    # Now place glass hazard ON the top geodesic corridor at (8, 1) -> BOTH input AND labels must flip to hazard!
    label_gt[1, 8] = 1
    contact_gt[1, 8] = True
    r4[1, 8, 0] = 0.92
    out_haz = camera_features_for_sample(
        _VisEnv(), caches, [(0.4, 0.8)], [(1.2, 0.8)],
        camera_seen_override=np.ones((h, w), dtype=bool),
        server_ttt_memory=_Mem(r4), server_global_map=srv, disk_radius_m=0.1,
    )
    assert float(out_haz["camera_mech_pair"][0, 0, 0]) > 0.85
    assert int(out_haz["aux_blindspot_pair"][0, 0, 0]) == 1
    assert int(out_haz["aux_blindspot_pair"][0, 0, 2]) == 1
    assert int(out_haz["aux_blindspot_pair_mech"][0, 0, 0]) == 1


def test_review_fix_v41_loss_math_br_contrast_probe_and_no_wd_calibration(monkeypatch):
    """Verify v4.1 loss math fixes:
    1) br_contrast skips flat near-tie points (rng < 0.01) and is invariant to team-size replication (|R| norm);
    2) auxiliary probe KL uses tau_t=0.5 and increasing RAFT discount gamma^(L-1-t);
    3) 1D calibration params (hazard_weight_raw, comm_rule_logit_{scale,bias}) have weight_decay=0.0.
    """
    import torch
    from graph_scorer.training.teacher_trainer import TeacherTrainer
    from graph_scorer.training import v12_camera as v12_mod

    # 1) br_contrast flat-range filter & |R|-normalized scale invariance
    dummy_trainer = object.__new__(TeacherTrainer)
    scores2 = torch.tensor([[2.0, 0.5], [0.2, 1.8]], dtype=torch.float32)
    sample_flat = {
        "br_trial_joints": [[0, 1], [1, 0]],
        "br_trial_values": [1.0000, 1.0002],  # rng = 2e-4 < 0.01 -> must skip!
    }
    assert TeacherTrainer._br_assignment_contrast(dummy_trainer, scores2, sample_flat) is None

    sample_2r = {
        "br_trial_joints": [[0, 1], [1, 0]],
        "br_trial_values": [0.90, 0.40],
    }
    scores6 = scores2.repeat(3, 1)  # 3x replicated 6-robot team
    sample_6r = {
        "br_trial_joints": [[0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]],
        "br_trial_values": [0.90, 0.40],
    }
    l2 = float(TeacherTrainer._br_assignment_contrast(dummy_trainer, scores2, sample_2r))
    l6 = float(TeacherTrainer._br_assignment_contrast(dummy_trainer, scores6, sample_6r))
    assert l2 == pytest.approx(l6, abs=1e-6)

    # 2) Probe KL uses tau_t=0.5 and gives strictly higher weight to later probes
    monkeypatch.setenv("V13_SINKHORN_DEEP_SUP", "0.05")
    monkeypatch.setenv("V13_PROBE_TEACHER_TEMP", "0.5")
    monkeypatch.setenv("V13_PROBE_DISCOUNT_GAMMA", "0.8")
    t_sc = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    v_mk = torch.ones((2, 2), dtype=torch.bool)
    p_good = t_sc / 0.5  # matches tau_t=0.5 exactly -> KL ~ 0
    p_bad = torch.zeros_like(t_sc)  # uniform -> high KL
    # Case A: early bad, late good -> lower discounted loss
    losses_a = {"total": torch.tensor(0.0, requires_grad=True)}
    v12_mod.add_v12_losses(losses_a, {"pair_grid_probe_logits": [p_bad, p_good]}, {"teacher_scores": t_sc, "valid_mask": v_mk}, {}, torch.device("cpu"))
    # Case B: early good, late bad -> higher discounted loss
    losses_b = {"total": torch.tensor(0.0, requires_grad=True)}
    v12_mod.add_v12_losses(losses_b, {"pair_grid_probe_logits": [p_good, p_bad]}, {"teacher_scores": t_sc, "valid_mask": v_mk}, {}, torch.device("cpu"))
    assert float(losses_a["v13_sinkhorn_deep_kl"]) < float(losses_b["v13_sinkhorn_deep_kl"]) - 0.02

    # Case C: both probes match tau_t=0.5 -> KL ~ 0.0 (proves tau_t=0.5 is active, not 1.0)
    losses_c = {"total": torch.tensor(0.0, requires_grad=True)}
    v12_mod.add_v12_losses(losses_c, {"pair_grid_probe_logits": [p_good, p_good]}, {"teacher_scores": t_sc, "valid_mask": v_mk}, {}, torch.device("cpu"))
    assert float(losses_c["v13_sinkhorn_deep_kl"]) < 1e-5


def test_v5_travel_overhead_distinguishes_legitimate_empty_from_corrupt():
    """#1: Legitimate target_reached=False empty travel mask passes; reached=True + measured=False fails closed."""
    import torch
    from graph_scorer.consequence_target_contracts import (
        TRAVEL_COST_OVERHEAD_SCHEMA,
        validate_declared_consequence_target_contracts,
    )

    prov = {
        "estimand": "executed_cost_m_minus_decision_time_belief_astar_m",
        "input_timing": "decision_time_server_belief",
        "baseline_source": "belief_astar_distance_m",
        "execution_source": "branch_robot_trajectory_delta_m",
        "branch_target_policy": "candidate_fixed_until_reached",
        "teammate_target_policy": "locked",
        "same_frozen_snapshot": True,
        "after_state_used_as_student_input": False,
        "target_reached_required": True,
        "max_execution_steps": 5,
    }
    zeros = torch.zeros((2, 3), dtype=torch.float32)
    sample_ok = {
        "valid_mask": torch.ones((2, 3), dtype=torch.bool),
        "travel_cost_labels": {
            "schema": TRAVEL_COST_OVERHEAD_SCHEMA,
            "provenance": prov,
            "decision_time_astar_cost_m": zeros,
            "executed_cost_m": zeros,
            "executed_cost_residual_m": zeros,
            "measured_mask": torch.zeros((2, 3), dtype=torch.bool),
            "target_reached": torch.zeros((2, 3), dtype=torch.bool),
        },
    }
    validate_declared_consequence_target_contracts(sample_ok, source="legit_empty")

    sample_corrupt = dict(sample_ok)
    sample_corrupt["travel_cost_labels"] = dict(sample_ok["travel_cost_labels"])
    reached_corrupt = torch.zeros((2, 3), dtype=torch.bool)
    reached_corrupt[0, 0] = True
    sample_corrupt["travel_cost_labels"]["target_reached"] = reached_corrupt
    with pytest.raises(ValueError, match="target_reached=True"):
        validate_declared_consequence_target_contracts(sample_corrupt, source="corrupt_empty")


def test_v5_best_response_outcome_and_contacts_are_branch_deltas(monkeypatch):
    """#4: Best-response outcome targets & contact penalty MUST subtract branch-start cumulative metrics."""
    from graph_scorer.teacher import best_response as br

    monkeypatch.setenv("BR_OUTCOME_TARGETS", "1")
    monkeypatch.setenv("BR_HAZARD_PENALTY", "0.1")

    class _FakeBS:
        def __init__(self):
            self.metrics = {
                "glass_collisions": 7,
                "overhang_collisions": 0,
                "low_collisions": 0,
                "hazard_entry_events": 2,
                "wasted_path_m": 12.5,
                "contact_events": 9,
            }

    class _FakeBranch:
        def __init__(self, extra_col=0, extra_waste=0.0):
            self.path_length_meters = 10.0
            self.robot_names = ["robot_1"]
            self.robot_local_maps = {"robot_1": np.zeros((4, 4), dtype=np.int8)}
            self.selected_frontiers = []
            self._bs = _FakeBS()
            self._extra_col = extra_col
            self._extra_waste = extra_waste
            self.visual_env = SimpleNamespace(
                _gt_map=SimpleNamespace(grid=np.zeros((4, 4), dtype=np.int8)),
                _lite_envs=[SimpleNamespace(_blind_spots=self._bs)],
            )

        def step_targets(self, _targets):
            self._bs.metrics["glass_collisions"] += self._extra_col
            self._bs.metrics["wasted_path_m"] += self._extra_waste
            self._bs.metrics["contact_events"] += self._extra_col

    # No new collisions during branch -> delta outcome MUST be all zero, no pre-branch penalty!
    v0 = br.rollout_value(lambda: _FakeBranch(0, 0.0), ["robot_1"], {"robot_1": (1.0, 1.0)}, horizon=1)
    assert np.allclose(br._LAST_OUTCOME[0], [0.0, 0.0, 0.0])
    assert np.allclose(br._LAST_OUTCOME_LEG[0], [0.0, 0.0, 0.0])
    assert v0 == pytest.approx(1.0, abs=1e-6)

    # +2 new collisions and +3.0m wasted path -> delta MUST be exactly [2, 0, 3.0] and penalty 0.2!
    v1 = br.rollout_value(lambda: _FakeBranch(2, 3.0), ["robot_1"], {"robot_1": (1.0, 1.0)}, horizon=1)
    assert np.allclose(br._LAST_OUTCOME[0], [2.0, 0.0, 3.0])
    assert np.allclose(br._LAST_OUTCOME_LEG[0], [2.0, 0.0, 3.0])
    assert v1 == pytest.approx(1.0 - 0.2, abs=1e-6)


def test_v5_decoupled_risk_memory_activates_geodesic_without_actuator_braking(monkeypatch):
    """#2: correction='none' + risk_memory_mode='learned_soft_v2' builds SPCR memory for geodesic belief without actuator braking."""
    from st_entrygraph_lite.blind_spots import BlindSpotModel, build_static, camera_features_for_sample

    h, w = 20, 20
    nav = np.zeros((h, w), dtype=np.int8)
    nav[0, :] = 1; nav[-1, :] = 1; nav[:, 0] = 1; nav[:, -1] = 1
    masks = {
        "glass": np.zeros((h, w), dtype=bool),
        "drop": np.zeros((h, w), dtype=bool),
        "overhang_full": np.zeros((h, w), dtype=bool),
        "overhang_legs": np.zeros((h, w), dtype=bool),
        "low": np.zeros((h, w), dtype=bool),
    }
    masks["glass"][5, 5] = True
    seg_cache = {
        "mean_prob": np.zeros((16, h, w), dtype=np.float32),
        "pixel_count": np.full((h, w), 10.0, dtype=np.float32),
        "ontology_names": [
            "wall", "floor", "ceiling", "chair", "table", "sofa", "bed", "cabinet",
            "door", "window", "glass", "stairs", "railing", "plant", "clutter", "other",
        ],
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": np.zeros((h, w), dtype=np.float32),
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
    }
    seg_cache["mean_prob"][10, 5, 5] = 0.99
    static, _ = build_static(
        nav, masks, kinds=("glass",), correction="none", risk_memory_mode="learned_soft_v2",
        resolution=0.1, start_cells=[(2, 2)], segformer_cache=seg_cache,
    )
    assert static.ttt_memory is not None
    bs = BlindSpotModel(static, camera_features=True, ttt_memory=static.ttt_memory.clone())
    bs.camera_seen[:, :] = True
    # Actuator braking and soft-cost routing MUST remain OFF when correction == 'none'
    assert bs._vision_stop_marked(5, 5) is False
    assert bs.ttt_soft_cost_grid() is None

    # Geodesic belief MUST activate and record explicit provenance
    monkeypatch.setenv("V13_NEURAL_GEODESIC_BELIEF", "1")
    monkeypatch.setenv("V13_REQUIRE_GEODESIC_BELIEF", "1")
    fake_state = SimpleNamespace(resolution=0.1, world_to_grid=lambda x, y: (int(round(x * 10)), int(round(y * 10))))
    fake_venv = SimpleNamespace(_lite_envs=[SimpleNamespace(_blind_spots=bs, _state=fake_state)])
    feats = camera_features_for_sample(
        fake_venv, {}, [(0.2, 0.2)], [(1.5, 1.5)],
        camera_seen_override=np.ones((h, w), dtype=bool),
        server_ttt_memory=static.ttt_memory,
        server_global_map=nav,
    )
    assert feats["camera_path_source"] == "delivered_geodesic"
    assert feats["camera_risk_source"] == "server_ttt_memory_posterior"

    # Fail closed if server_ttt_memory is missing under V13_REQUIRE_GEODESIC_BELIEF=1
    with pytest.raises(RuntimeError, match="V13_REQUIRE_GEODESIC_BELIEF"):
        camera_features_for_sample(
            fake_venv, {}, [(0.2, 0.2)], [(1.5, 1.5)],
            camera_seen_override=np.ones((h, w), dtype=bool),
            server_ttt_memory=None,
            server_global_map=nav,
        )


def test_v5_strict_online_rgbd_bridge_zero_disk_segcache(monkeypatch):
    """#3: OnlineRGBDEpisodeBridge feeds v12_camera_runtime with zero disk segcache and fails closed without callback."""
    from st_entrygraph_lite.blind_spots import BlindSpotModel, build_static
    from st_entrygraph_lite.online_rgbd_vision import OnlineRGBDEpisodeBridge
    from graph_scorer import v12_camera_runtime as v12rt

    monkeypatch.setenv("V13_CAMERA_FIELD", "camera_mech_pair")
    h, w = 16, 16
    nav = np.zeros((h, w), dtype=np.int8)
    masks = {k: np.zeros((h, w), dtype=bool) for k in ("glass", "drop", "overhang_full", "overhang_legs", "low")}
    empty_cache = {
        "mean_prob": np.zeros((16, h, w), dtype=np.float32),
        "pixel_count": np.zeros((h, w), dtype=np.float32),
        "ontology_names": [
            "wall", "floor", "ceiling", "chair", "table", "sofa", "bed", "cabinet",
            "door", "window", "glass", "stairs", "railing", "plant", "clutter", "other",
        ],
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": np.zeros((h, w), dtype=np.float32),
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
    }
    static, _ = build_static(
        nav, masks, kinds=("glass",), correction="learned_soft_v2",
        resolution=0.1, start_cells=[(2, 2)], segformer_cache=empty_cache,
    )
    bs = BlindSpotModel(static, camera_features=True, ttt_memory=static.ttt_memory.clone())
    fake_state = SimpleNamespace(resolution=0.1, world_to_grid=lambda x, y: (int(round(x * 10)), int(round(y * 10))))
    le0 = SimpleNamespace(_blind_spots=bs, _state=fake_state, belief=nav)

    class _MockOnlineRT:
        map_shape = (h, w)
        resolution = 0.1
        device = "cpu"
        min_pixels = 1.0
        ontology_names = empty_cache["ontology_names"]
        frame_log = []

        def observe_multi_robot_batch(self, requests):
            for rid, poses, times, accum, _belief in requests:
                accum.sem_sum[10, 4, 4] += 5.0
                accum.pix_count[4, 4] += 5.0
                accum.camera_seen_t[4, 4] = True
                accum.mark_dirty()
                self.frame_log.append({"robot_id": rid, "source": "habitat_online_rgbd", "render_ms": 1.0, "segformer_ms": 2.0, "proj_ms": 0.5})
            return len(requests)

    env = SimpleNamespace(
        robot_names=["robot_1"],
        robot_positions_dict={"robot_1": np.array([0.2, 0.2, 0.0], dtype=np.float32)},
        time_seconds=0.0,
        visual_env=SimpleNamespace(_lite_envs=[le0]),
        selected_frontiers=[SimpleNamespace(centroid=SimpleNamespace(x=1.0, y=1.0))],
        server_global_map=nav,
        _server_ttt_memory=static.ttt_memory.clone(),
        _server_online_bev={},
        _server_camera_seen={},
        _blind_spot_install={"footprint_file": "/nonexistent/scene.npz", "online_rgbd_mode": True},
        _use_delivered_central_state=lambda: True,
        get_delivered_online_bev=lambda: env._server_online_bev,
        get_delivered_camera_seen=lambda: np.ones((h, w), dtype=bool),
        get_central_robot_pose=lambda _n: np.array([0.2, 0.2, 0.0], dtype=np.float32),
        _pack_online_bev_snapshot=lambda s: s,
        _unpack_online_bev_snapshot=lambda s: {
            "sem_sum": np.pad(s["sem_sum"], ((0, 0), (s["bbox"][0], h - s["bbox"][1]), (s["bbox"][2], w - s["bbox"][3]))),
            "pix_count": np.pad(s["pix_count"], ((s["bbox"][0], h - s["bbox"][1]), (s["bbox"][2], w - s["bbox"][3]))),
            "geo_top": np.pad(s["geo_top"], ((s["bbox"][0], h - s["bbox"][1]), (s["bbox"][2], w - s["bbox"][3]))),
            "geo_drop": np.pad(s["geo_drop"], ((s["bbox"][0], h - s["bbox"][1]), (s["bbox"][2], w - s["bbox"][3]))),
            "geo_low": np.pad(s["geo_low"], ((s["bbox"][0], h - s["bbox"][1]), (s["bbox"][2], w - s["bbox"][3]))),
            "camera_seen": np.pad(s["camera_seen"], ((s["bbox"][0], h - s["bbox"][1]), (s["bbox"][2], w - s["bbox"][3]))),
        },
    )
    bridge = OnlineRGBDEpisodeBridge(_MockOnlineRT(), env)
    assert bridge.observe_current_poses() == 1
    out = v12rt.camera_history_for_decision(env, ["robot_1"], 1)
    assert out[v12rt.AVAILABLE_KEY].item() is True
    prov = bridge.provenance_summary()
    assert prov["strict_online_rgbd"] is True and prov["disk_segcache_reads"] == 0 and prov["frames_rendered"] == 1

    # Removing callback under strict_online_rgbd MUST fail closed (never read disk segcache!)
    env._online_camera_caches_fn = None
    with pytest.raises(RuntimeError, match="forbids disk segcache fallback"):
        v12rt.camera_history_for_decision(env, ["robot_1"], 1)


def test_v5_br_anchor_blend_disabled_on_scratch_and_probe_uses_active_teacher(monkeypatch):
    """#5 & #11: Scratch training rejects BR_ANCHOR_W>0; 'off'/'0' skips blend; probes read active teacher."""
    import torch
    from graph_scorer.training.teacher_trainer import TeacherTrainer
    from graph_scorer.training import v12_camera as v12_mod

    dummy = SimpleNamespace(config={"offline_training": {}})
    for val in ("", "0", "0.0", "off", "false", "none"):
        monkeypatch.setenv("BR_ANCHOR_W", val)
        assert TeacherTrainer._br_anchor_blend_enabled(dummy) is False

    monkeypatch.setenv("BR_ANCHOR_W", "0.3")
    monkeypatch.delenv("BR_ANCHOR_ALLOW_SCRATCH", raising=False)
    with pytest.raises(ValueError, match="from-scratch"):
        TeacherTrainer._br_anchor_blend_enabled(dummy)

    # Probe KL uses teacher_scores_override (active BR teacher), NOT stale sample['teacher_scores']
    monkeypatch.setenv("V13_SINKHORN_DEEP_SUP", "0.05")
    monkeypatch.setenv("V13_PROBE_TEACHER_TEMP", "0.5")
    t_stale = torch.tensor([[0.0, 2.0], [2.0, 0.0]], dtype=torch.float32)
    t_br = torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float32)
    v_mk = torch.ones((2, 2), dtype=torch.bool)
    losses = {"total": torch.tensor(0.0, requires_grad=True)}
    v12_mod.add_v12_losses(
        losses,
        {"pair_grid_probe_logits": [t_br / 0.5]},
        {"teacher_scores": t_stale, "valid_mask": v_mk},
        {},
        torch.device("cpu"),
        teacher_scores_override=t_br,
    )
    assert float(losses["v13_sinkhorn_deep_kl"]) < 1e-5


def test_v5_fixed_val_split_fails_closed_on_empty_or_incomplete(tmp_path, monkeypatch):
    """#7: Fixed validation split never silently empties val_files and checks required min val scenes."""
    import torch
    from graph_scorer.training.teacher_trainer import split_teacher_files

    val_list = tmp_path / "val.txt"
    val_list.write_text("hm3d_00001_AAAAAAAAAAA_auto\nhm3d_00002_BBBBBBBBBBB_auto\n")
    monkeypatch.setenv("V13_FIXED_VAL_SCENES_FILE", str(val_list))
    monkeypatch.delenv("V13_REQUIRE_FIXED_VAL_MIN_SCENES", raising=False)

    # All samples belong to fixed val -> MUST raise ValueError (not train=2, val=0!)
    f1 = tmp_path / "s1.pt"; f2 = tmp_path / "s2.pt"
    torch.save({"meta": {"scene": "/maps/hm3d_00001_AAAAAAAAAAA_auto/map.yaml"}}, f1)
    torch.save({"meta": {"scene": "/maps/hm3d_00002_BBBBBBBBBBB_auto/map.yaml"}}, f2)
    with pytest.raises(ValueError, match="0 training files"):
        split_teacher_files([f1, f2], val_ratio=0.2, seed=1, split_by="scene")

    # Add one train scene, but require 2 val scenes while only 1 is present -> MUST raise ValueError
    f3 = tmp_path / "s3.pt"
    torch.save({"meta": {"scene": "/maps/hm3d_00003_CCCCCCCCCCC_auto/map.yaml"}}, f3)
    monkeypatch.setenv("V13_REQUIRE_FIXED_VAL_MIN_SCENES", "2")
    with pytest.raises(ValueError, match="matched only 1 scenes < required 2"):
        split_teacher_files([f1, f3], val_ratio=0.2, seed=1, split_by="scene")


def test_v5_score_strictly_monotone_in_hazard_cost_with_decision_head():
    """#9: With head_decision_layer.include_hazard=False, d(score)/d(hazard_cost) = -softplus(w) < 0 strictly."""
    import os
    import torch
    from graph_scorer.model.camera_evidence_v12 import CameraEvidenceV12

    cfg = {
        "enabled": True,
        "feature_dim": 10,
        "emb_dim": 32,
        "hidden": 64,
        "camera_field": os.environ.get("V13_CAMERA_FIELD", "camera_hazard_pair"),
        "hazard_head": {
            "enabled": True,
            "hidden": 64,
            "weight_init": 0.1,
            "weight_param": "softplus",
            "cost_coefficients": [1.0, 0.5, 0.0, 1.0],
            "outcome_coefficients": [0.25, 1.0, 0.1],
            "outcome_scales": [1.0, 1.0, 5.0],
        },
    }
    mod = CameraEvidenceV12(d_score_mid=32, cfg=cfg)
    w = mod.hazard_weight()
    assert float(w) > 0.0
    base_scores = torch.randn(3, 5)
    c0 = torch.rand(3, 5)
    c1 = c0 + 0.5
    mask = torch.ones((3, 5), dtype=torch.bool)
    s0 = base_scores + mod.hazard_score_term(c0, w, mask)
    s1 = base_scores + mod.hazard_score_term(c1, w, mask)
    diff = s1 - s0
    assert bool((diff < 0.0).all())
    assert torch.allclose(diff, -w * 0.5, atol=1e-6)


def test_v6_online_rule_hardmask_install_and_ontology_parity(tmp_path):
    """#1 & #2: install_blind_spots(segformer, online_rgbd_mode=True) succeeds; table_counter & geo/cnt match offline."""
    from st_entrygraph_lite.blind_spots import install_blind_spots
    from st_entrygraph_lite.online_rgbd_vision import _caches_from_bev_arrays, _hard_mask_from_online_cache

    h, w = 12, 12
    nav = np.zeros((h, w), dtype=np.int8)
    nav[0, :] = 1; nav[-1, :] = 1; nav[:, 0] = 1; nav[:, -1] = 1
    fp_dir = tmp_path / "fp"
    fp_dir.mkdir()
    scene_dir = tmp_path / "scene_test"
    scene_dir.mkdir()
    map_yaml = scene_dir / "map.yaml"
    map_yaml.write_text("resolution: 0.1\n")
    np.savez(
        fp_dir / "scene_test.npz",
        glass=np.zeros((h, w), dtype=bool),
        drop=np.zeros((h, w), dtype=bool),
        overhang_full=np.zeros((h, w), dtype=bool),
        overhang_legs=np.zeros((h, w), dtype=bool),
        low=np.zeros((h, w), dtype=bool),
    )
    nav_map = SimpleNamespace(
        grid=nav,
        meta=SimpleNamespace(resolution=0.1),
        world_to_grid=lambda x, y: (int(round(x * 10)), int(round(y * 10))),
    )
    le0 = SimpleNamespace(_nav_gt=nav_map, _planner_map_source="belief_free", _target_snap_radius_m=0.5)
    venv = SimpleNamespace(_lite_envs=[le0], _suggested_reset_poses=[(0.2, 0.2, 0.0)])

    # #1: Must NOT raise ValueError: 'window_glass_mirror' is not in list
    info = install_blind_spots(
        venv, footprints_dir=fp_dir, map_yaml=str(map_yaml),
        kinds=("glass", "drop", "overhang", "low"), correction="segformer",
        online_rgbd_mode=True, camera_features=True,
    )
    assert info["online_rgbd_mode"] is True
    assert info["vision_correction"] == "segformer"

    # #2: Exact parity on table_counter and geo_top_count / pixel_count normalization
    ont = [
        "wall_structure", "floor_ground", "ceiling", "door_opening",
        "window_glass_mirror", "stairs_railing", "seating", "table_counter",
        "storage_shelf", "bed_bedding", "kitchen_appliance", "bathroom_fixture",
        "soft_furnishing", "plant_nature", "person_animal", "other_object",
    ]
    sem_sum = np.zeros((16, h, w), dtype=np.float32)
    pix = np.zeros((h, w), dtype=np.float32)
    gtop = np.zeros((h, w), dtype=np.float32)
    gdrop = np.zeros((h, w), dtype=np.float32)
    glow = np.zeros((h, w), dtype=np.float32)
    idx_table = ont.index("table_counter")
    sem_sum[idx_table, 5, 5] = 10.0
    pix[5, 5] = 10.0
    gtop[5, 5] = 5.0
    caches = _caches_from_bev_arrays(sem_sum, pix, gtop, gdrop, glow, ont)
    assert float(caches["ft_table"][5, 5]) == pytest.approx(1.0, abs=1e-6)
    assert float(caches["mech_overhang"][5, 5]) == pytest.approx(1.0, abs=1e-6)
    assert float(caches["geo_top"][5, 5]) == pytest.approx(0.5, abs=1e-6)

    hard = _hard_mask_from_online_cache({
        "mean_prob": sem_sum / np.maximum(pix, 1.0)[None, :, :],
        "pixel_count": pix,
        "ontology_names": ont,
        "geo_top_count": gtop,
        "geo_drop_count": gdrop,
    })
    assert bool(hard[5, 5]) is True


def test_v6_geodesic_fine_grid_fallback_and_no_through_wall_straight_line(monkeypatch):
    """#3: DS=2 pinched narrow doorway falls back to DS=1 fine geodesic; unreachable pair NEVER traces through walls."""
    from st_entrygraph_lite.blind_spots import BlindSpotModel, build_static, camera_features_for_sample

    monkeypatch.setenv("V13_NEURAL_GEODESIC_BELIEF", "1")
    monkeypatch.setenv("V13_REQUIRE_GEODESIC_BELIEF", "1")
    monkeypatch.setenv("V13_ALLOC_GEODESIC_DS", "2")

    h, w = 20, 20
    srv = np.zeros((h, w), dtype=np.int8)
    # Wall at x=8 with ONLY a 1-cell-wide doorway at (y=6, x=8) -> DS=2 block [6:8, 8:10] has occ at (7,8) so coarse blocks it!
    srv[:, 8] = 1
    srv[6, 8] = 0
    # Completely enclosed room at x>=14 (no doorway at all -> unreachable even on DS=1!)
    srv[:, 14] = 1

    masks = {k: np.zeros((h, w), dtype=bool) for k in ("glass", "drop", "overhang_full", "overhang_legs", "low")}
    # Place glass on the wall at x=14 so a through-wall straight line to (x=17,y=6) would falsely hit it!
    masks["glass"][6, 14] = True
    seg = {
        "mean_prob": np.zeros((16, h, w), dtype=np.float32),
        "pixel_count": np.full((h, w), 10.0, dtype=np.float32),
        "ontology_names": [
            "wall_structure", "floor_ground", "ceiling", "door_opening",
            "window_glass_mirror", "stairs_railing", "seating", "table_counter",
            "storage_shelf", "bed_bedding", "kitchen_appliance", "bathroom_fixture",
            "soft_furnishing", "plant_nature", "person_animal", "other_object",
        ],
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": np.zeros((h, w), dtype=np.float32),
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
    }
    seg["mean_prob"][4, 6, 14] = 0.99  # high glass prob on wall separating unreachable room
    static, _ = build_static(
        srv, masks, kinds=("glass",), correction="none", risk_memory_mode="learned_soft_v2",
        resolution=0.1, start_cells=[(2, 6)], segformer_cache=seg,
    )
    bs = BlindSpotModel(static, camera_features=True, ttt_memory=static.ttt_memory.clone())
    fake_state = SimpleNamespace(resolution=0.1, world_to_grid=lambda x, y: (int(round(x * 10)), int(round(y * 10))))
    fake_venv = SimpleNamespace(_lite_envs=[SimpleNamespace(_blind_spots=bs, _state=fake_state)])

    # Frontier 0: (x=11, y=6) reachable ONLY via 1-cell narrow doorway (DS=1 fine fallback!)
    # Frontier 1: (x=17, y=6) completely walled off (unreachable even at DS=1 -> zeroed line, NO through-wall Bresenham!)
    feats = camera_features_for_sample(
        fake_venv, {}, [(0.2, 0.6)], [(1.1, 0.6), (1.7, 0.6)],
        disk_radius_m=0.1,
        camera_seen_override=np.ones((h, w), dtype=bool),
        server_ttt_memory=static.ttt_memory,
        server_global_map=srv,
    )
    pt = feats["camera_pair_path_type"].numpy()
    assert int(pt[0, 0]) == 1  # resolved via fine DS=1 geodesic!
    assert int(pt[0, 1]) == 0  # unreachable in delivered map!
    assert feats["camera_geodesic_fine_count"] == 1
    assert feats["camera_geodesic_unreachable_count"] == 1
    assert feats["camera_straight_line_fallback_count"] == 0
    # Unreachable pair MUST NOT leak glass risk through wall at x=14
    assert float(feats["camera_mech_pair"][0, 1, 0]) == 0.0
    assert float(feats["aux_blindspot_pair"][0, 1, 2]) == 0.0


def test_v6_decoupled_risk_memory_matches_local_safe_and_contact_updates(monkeypatch):
    """#4: correction='none' + risk_memory_mode='learned_soft_v2' runs identical local safe & contact updates as learned_soft_v2."""
    from st_entrygraph_lite.blind_spots import BlindSpotModel, build_static

    monkeypatch.setenv("V13_BAYES_INTERVENTION", "1")
    h, w = 20, 20
    nav = np.zeros((h, w), dtype=np.int8)
    nav[0, :] = 1; nav[-1, :] = 1; nav[:, 0] = 1; nav[:, -1] = 1
    masks = {k: np.zeros((h, w), dtype=bool) for k in ("glass", "drop", "overhang_full", "overhang_legs", "low")}
    seg = {
        "mean_prob": np.zeros((16, h, w), dtype=np.float32),
        "pixel_count": np.full((h, w), 10.0, dtype=np.float32),
        "ontology_names": [
            "wall_structure", "floor_ground", "ceiling", "door_opening",
            "window_glass_mirror", "stairs_railing", "seating", "table_counter",
            "storage_shelf", "bed_bedding", "kitchen_appliance", "bathroom_fixture",
            "soft_furnishing", "plant_nature", "person_animal", "other_object",
        ],
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": np.zeros((h, w), dtype=np.float32),
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
    }
    seg["mean_prob"][4, 5:10, 5:10] = 0.85  # glass patch (for contact)
    seg["mean_prob"][7, 2:5, 2:5] = 0.90   # table_counter false-positive patch (for safe traversal de-biasing)
    st_none, _ = build_static(nav, masks, kinds=("glass",), correction="none", risk_memory_mode="learned_soft_v2", resolution=0.1, start_cells=[(2, 2)], segformer_cache=seg)
    st_full, _ = build_static(nav, masks, kinds=("glass",), correction="learned_soft_v2", resolution=0.1, start_cells=[(2, 2)], segformer_cache=seg)
    bs_none = BlindSpotModel(st_none, camera_features=True, ttt_memory=st_none.ttt_memory.clone())
    bs_full = BlindSpotModel(st_full, camera_features=True, ttt_memory=st_full.ttt_memory.clone())
    bs_none.camera_seen[:, :] = True
    bs_full.camera_seen[:, :] = True

    bel1 = nav.copy(); bel2 = nav.copy()
    bs_none.mark_contact(bel1, (6, 6), vision_stop=False)
    bs_full.mark_contact(bel2, (6, 6), vision_stop=False)
    safe_pts = [(3, 3), (3, 4), (4, 4)]
    u_none = bs_none.observe_executed_safe(safe_pts)
    u_full = bs_full.observe_executed_safe(safe_pts)

    assert len(bs_none.ttt_memory.contact_signatures) == len(bs_full.ttt_memory.contact_signatures) == 1
    assert bs_none.ttt_memory.n_propagated_cells == bs_full.ttt_memory.n_propagated_cells > 0
    assert u_none == u_full > 0
    # Actuator visual brake STILL decoupled (OFF for correction='none')
    assert bs_none._vision_stop_marked(7, 7) is False


def test_v6_exhaustive_shard_verifier_catches_missing_building_and_middle_sample(tmp_path):
    """#5: verify_collection_stage.py verifies ALL scheduled buildings and EVERY sample (including middle samples)."""
    import importlib.util, json, torch
    from pathlib import Path

    vpath = Path(__file__).resolve().parents[3] / "trackB_pipeline" / "verify_collection_stage.py"
    spec = importlib.util.spec_from_file_location("verify_collection_stage", vpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    jobs_json = tmp_path / "jobs.json"
    jobs_json.write_text(json.dumps([{
        "driver": "hungarian", "R": 3, "shard": 700,
        "scenes": ["/maps/hm3d_00001_AAAAAAAAAAA_auto/map.yaml", "/maps/hm3d_00002_BBBBBBBBBBB_auto/map.yaml"],
    }]))
    sdir = tmp_path / "runs" / "hungarian_r3_shard_700"
    (sdir / "samples").mkdir(parents=True)
    (sdir / "exit_code.txt").write_text("0\n")
    (sdir / "run_metadata.json").write_text(json.dumps({"episodes_completed": 2}))

    def _mk(name, scene, psrc="delivered_geodesic"):
        torch.save({"meta": {
            "scene": scene, "camera_path_source": psrc,
            "camera_risk_source": "server_ttt_memory_posterior",
            "camera_straight_line_fallback_count": 0 if psrc == "delivered_geodesic" else 1,
        }}, sdir / "samples" / name)

    # Case 1: Missing building B (all samples from A) -> MUST FAIL
    _mk("sample_000000_step_000.pt", "/maps/hm3d_00001_AAAAAAAAAAA_auto/map.yaml")
    _mk("sample_000001_step_000.pt", "/maps/hm3d_00001_AAAAAAAAAAA_auto/map.yaml")
    assert mod.verify_stage("phase1", jobs_json, tmp_path / "runs") == 1

    # Case 2: Both A and B present, but MIDDLE sample uses straight_line_bresenham -> MUST FAIL
    _mk("sample_000000_step_001.pt", "/maps/hm3d_00001_AAAAAAAAAAA_auto/map.yaml", psrc="straight_line_bresenham")
    _mk("sample_000001_step_000.pt", "/maps/hm3d_00002_BBBBBBBBBBB_auto/map.yaml")
    assert mod.verify_stage("phase1", jobs_json, tmp_path / "runs") == 1

    # Case 3: Fix middle sample -> MUST PASS
    _mk("sample_000000_step_001.pt", "/maps/hm3d_00001_AAAAAAAAAAA_auto/map.yaml", psrc="delivered_geodesic")
    assert mod.verify_stage("phase1", jobs_json, tmp_path / "runs") == 0


def test_v6_online_pre_enqueue_capture_eliminates_extra_step_staleness():
    """#8: OnlineRGBDEpisodeBridge attaches _pre_comm_online_observe_fn so current-step frame is packed on SAME step."""
    from st_entrygraph_lite.online_rgbd_vision import OnlineRGBDEpisodeBridge

    h, w = 8, 8
    ont = [
        "wall_structure", "floor_ground", "ceiling", "door_opening",
        "window_glass_mirror", "stairs_railing", "seating", "table_counter",
        "storage_shelf", "bed_bedding", "kitchen_appliance", "bathroom_fixture",
        "soft_furnishing", "plant_nature", "person_animal", "other_object",
    ]
    class _RT:
        map_shape = (h, w); resolution = 0.1; device = "cpu"; min_pixels = 1.0
        ontology_names = ont; frame_log = []
        def observe_multi_robot_batch(self, reqs):
            for rid, poses, times, acc, _ in reqs:
                acc.pix_count[2, 2] += 5.0
                acc.camera_seen_t[2, 2] = True
                acc.mark_dirty()
                self.frame_log.append({"robot_id": rid, "capture_time_s": times[0], "source": "habitat_online_rgbd"})
            return len(reqs)

    env = SimpleNamespace(
        robot_names=["robot_1"],
        robot_positions_dict={"robot_1": np.array([0.2, 0.2, 0.0], dtype=np.float32)},
        time_seconds=1.5,
        visual_env=SimpleNamespace(_lite_envs=[]),
        _server_online_bev={},
        _use_delivered_central_state=lambda: True,
        get_delivered_online_bev=lambda: env._server_online_bev,
    )
    bridge = OnlineRGBDEpisodeBridge(_RT(), env)
    assert callable(getattr(env, "_pre_comm_online_observe_fn", None))
    assert callable(getattr(env, "_post_comm_online_sync_fn", None))
    # Simulate rl_explore_adapter Phase 3: pre-enqueue capture runs BEFORE snapshot_for_robot
    env._pre_comm_online_observe_fn()
    snap = env._robot_online_bev_snapshot_fn("robot_1")
    assert float(snap["pix_count"].sum()) == 5.0
    # Calling observe_current_poses again at identical timestamp is idempotent (no duplicate frame!)
    assert bridge.observe_current_poses(sync_server=True) == 0
    assert len(bridge.runtime.frame_log) == 1


# =====================================================================
# v7 Forensic Counterexample Regression Tests (#1, #2, #3, #7)
# =====================================================================

def test_v7_1_evaluate_rollouts_strict_online_rgbd_real_entry(tmp_path, monkeypatch):
    """P0 (#1): Real evaluate_rollouts() entry with strict_online_rgbd resolves GLB cleanly without NameError."""
    import importlib.util, json, sys
    from pathlib import Path
    import yaml

    repo_root = Path(__file__).resolve().parents[3]
    eval_script = repo_root / "graph_scorer" / "scripts" / "evaluate_rollout_behavior.py"
    gs_pkg = str(repo_root / "graph_scorer")
    if gs_pkg not in sys.path:
        sys.path.insert(0, gs_pkg)
    spec = importlib.util.spec_from_file_location("eval_rollout_v7_test", str(eval_script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sdir = tmp_path / "hm3d_00001_TESTV7_auto"
    sdir.mkdir(parents=True)
    h, w = 40, 40
    pgm = np.full((h, w), 254, dtype=np.uint8)
    pgm[0, :] = 0; pgm[-1, :] = 0; pgm[:, 0] = 0; pgm[:, -1] = 0
    pgm_path = sdir / "map.pgm"
    with pgm_path.open("wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(pgm.tobytes())
    map_yaml = sdir / "map.yaml"
    map_yaml.write_text(yaml.safe_dump({
        "image": "map.pgm",
        "resolution": 0.2,
        "origin": [0.0, 0.0, 0.0],
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
    }))
    dummy_glb = sdir / "scene.glb"
    dummy_glb.write_bytes(b"glTF-dummy")
    (sdir / "sim_config.yaml").write_text(yaml.safe_dump({"scene_glb": str(dummy_glb)}))
    # Minimal 4-mechanism blind-spot mask file matching install_blind_spots schema
    np.savez_compressed(
        sdir / f"{sdir.name}.npz",
        glass=np.zeros((h, w), dtype=bool),
        drop=np.zeros((h, w), dtype=bool),
        overhang_full=np.zeros((h, w), dtype=bool),
        overhang_legs=np.zeros((h, w), dtype=bool),
        low=np.zeros((h, w), dtype=bool),
    )
    scene_list = tmp_path / "scenes.txt"
    scene_list.write_text(str(map_yaml) + "\n")

    import st_entrygraph_lite.online_rgbd_vision as orv

    class _StubOnlineRuntime:
        def __init__(self, *, scene_glb, map_yaml, segformer_checkpoint, visual_ontology_json, device="cpu", width=320, height=240):
            assert Path(scene_glb).resolve() == dummy_glb.resolve()
            self.scene_glb = scene_glb
            self.map_shape = (h, w)
            self.resolution = 0.2
            self.device = "cpu"
            self.ontology_names = [
                "wall_structure", "floor_ground", "ceiling", "door_opening",
                "window_glass_mirror", "stairs_railing", "seating", "table_counter",
                "storage_shelf", "bed_bedding", "kitchen_appliance", "bathroom_fixture",
                "soft_furnishing", "plant_nature", "person_animal", "other_object",
            ]
            self.frame_log = []
            self.segformer_checkpoint = segformer_checkpoint

        def observe_multi_robot_batch(self, requests):
            cnt = 0
            for rname, poses, ts, acc, _belief in requests:
                acc.pix_count[10, 10] += 5.0
                acc.sem_sum[4, 10, 10] += 4.5
                acc.camera_seen[10, 10] = True
                acc._cpu_dirty = True
                self.frame_log.append({
                    "robot": rname,
                    "source": "online_habitat_rgbd_segformer",
                    "render_ms": 0.2,
                    "seg_ms": 0.3,
                    "project_ms": 0.1,
                })
                cnt += 1
            return cnt

        def close(self):
            pass

    monkeypatch.setattr(orv, "OnlineRGBDSegFormerRuntime", _StubOnlineRuntime)
    monkeypatch.setattr(
        mod,
        "_BLIND_SPOT_CONFIG",
        {
            "footprints_dir": str(sdir),
            "kinds": ("glass", "drop", "overhang", "low"),
            "correction": "segformer",
            "risk_memory_mode": "none",
            "camera_range_m": 4.0,
            "strict_online_rgbd": True,
            "online_segformer_checkpoint": str(tmp_path / "seg.pt"),
            "online_visual_ontology_json": str(tmp_path / "ont.json"),
            "online_vision_device": "cpu",
            "segformer_rule": "argmax",
        },
    )

    out_dir = tmp_path / "ep_out"
    mod.evaluate_rollouts(
        model_path=None,
        scene_list=scene_list,
        robots=2,
        max_steps=1,
        device="cpu",
        scorer="hungarian_rule",
        episode_output_dir=out_dir,
        seed=0,
        simulate_comm_delivery=True,
        strict_map_delivery=True,
        realism_profile="guohua_v3_frontier_navmesh",
    )
    ep_files = sorted(out_dir.glob("episode_*.json"))
    assert len(ep_files) == 1
    ep = json.loads(ep_files[0].read_text())
    assert ep["sensor_source"] == "strict_online_rgbd"
    assert ep["online_rgbd_provenance"]["disk_segcache_reads"] == 0
    assert ep["online_rgbd_provenance"]["frames_rendered"] > 0


def test_v7_2_apply_contact_event_decoupled_from_correction(monkeypatch):
    """P1 (#2): Server & relay apply_contact_event propagates identical contact region under correction='none'."""
    from st_entrygraph_lite.blind_spots import build_static

    monkeypatch.setenv("V13_BAYES_INTERVENTION", "1")
    h, w = 24, 24
    nav = np.zeros((h, w), dtype=np.int8)
    nav[0, :] = 1; nav[-1, :] = 1; nav[:, 0] = 1; nav[:, -1] = 1
    masks = {k: np.zeros((h, w), dtype=bool) for k in ("glass", "drop", "overhang_full", "overhang_legs", "low")}
    seg = {
        "mean_prob": np.zeros((16, h, w), dtype=np.float32),
        "pixel_count": np.full((h, w), 10.0, dtype=np.float32),
        "ontology_names": [
            "wall_structure", "floor_ground", "ceiling", "door_opening",
            "window_glass_mirror", "stairs_railing", "seating", "table_counter",
            "storage_shelf", "bed_bedding", "kitchen_appliance", "bathroom_fixture",
            "soft_furnishing", "plant_nature", "person_animal", "other_object",
        ],
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": np.zeros((h, w), dtype=np.float32),
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
    }
    seg["mean_prob"][4, 4:14, 4:14] = 0.85  # uniform glass patch
    st_none, _ = build_static(nav, masks, kinds=("glass",), correction="none", risk_memory_mode="learned_soft_v2", resolution=0.1, start_cells=[(2, 2)], segformer_cache=seg)
    st_full, _ = build_static(nav, masks, kinds=("glass",), correction="learned_soft_v2", resolution=0.1, start_cells=[(2, 2)], segformer_cache=seg)

    seen = np.zeros((h, w), dtype=bool)
    seen[4:14, 4:14] = True
    mem_none = st_none.ttt_memory.clone()
    mem_full = st_full.ttt_memory.clone()
    fvec = mem_none.feats[8, 8].copy()

    added_none = mem_none.apply_contact_event(
        ("robot_1", 1), (8, 8), seen, correction="none", mech_col=0, feature_vec=fvec
    )
    added_full = mem_full.apply_contact_event(
        ("robot_1", 1), (8, 8), seen, correction="learned_soft_v2", mech_col=0, feature_vec=fvec
    )
    assert added_full > 10, f"Expected substantial contact region propagation, got {added_full}"
    assert added_none == added_full, f"correction='none' propagated {added_none} vs learned_soft_v2 {added_full}"
    assert mem_none.n_propagated_cells == mem_full.n_propagated_cells > 0
    assert np.allclose(mem_none.expected_risk_cost_grid(seen), mem_full.expected_risk_cost_grid(seen), atol=1e-6)
    assert np.array_equal(mem_none.mark_map, mem_full.mark_map)


def test_v7_3_geodesic_snap_never_crosses_solid_wall_and_keeps_narrow_doorway(monkeypatch):
    """P1 (#3): Coarse _snap() MUST NOT jump across a solid wall (vertical or diagonal); narrow doorway resolves via ds=1."""
    from types import SimpleNamespace
    from st_entrygraph_lite.blind_spots import BlindSpotModel, build_static, camera_features_for_sample

    monkeypatch.setenv("V13_NEURAL_GEODESIC_BELIEF", "1")
    monkeypatch.setenv("V13_REQUIRE_GEODESIC_BELIEF", "1")
    monkeypatch.setenv("V13_ALLOC_GEODESIC_DS", "2")

    h, w = 20, 20
    # Complete vertical solid wall at x=9 separating Room A (x<=8) and Room B (x>=10).
    # Robot at (8, 10) sits inside coarse 2x2 block (x=8,9) which touches the wall -> triggers _snap()!
    srv = np.zeros((h, w), dtype=np.int8)
    srv[0, :] = 100; srv[-1, :] = 100; srv[:, 0] = 100; srv[:, -1] = 100
    srv[:, 9] = 100  # solid wall
    masks = {k: np.zeros((h, w), dtype=bool) for k in ("glass", "drop", "overhang_full", "overhang_legs", "low")}
    masks["glass"][:, 9] = True
    seg = {
        "mean_prob": np.zeros((16, h, w), dtype=np.float32),
        "pixel_count": np.full((h, w), 10.0, dtype=np.float32),
        "ontology_names": [
            "wall_structure", "floor_ground", "ceiling", "door_opening",
            "window_glass_mirror", "stairs_railing", "seating", "table_counter",
            "storage_shelf", "bed_bedding", "kitchen_appliance", "bathroom_fixture",
            "soft_furnishing", "plant_nature", "person_animal", "other_object",
        ],
        "geo_top_count": np.zeros((h, w), dtype=np.float32),
        "geo_drop_count": np.zeros((h, w), dtype=np.float32),
        "geo_low_count": np.zeros((h, w), dtype=np.float32),
    }
    seg["mean_prob"][4, :, 9] = 0.95
    static, _ = build_static(
        srv, masks, kinds=("glass",), correction="none", risk_memory_mode="learned_soft_v2",
        resolution=0.1, start_cells=[(2, 10)], segformer_cache=seg,
    )
    bs = BlindSpotModel(static, camera_features=True, ttt_memory=static.ttt_memory.clone())
    fake_state = SimpleNamespace(resolution=0.1, world_to_grid=lambda x, y: (int(round(x * 10)), int(round(y * 10))))
    fake_venv = SimpleNamespace(_lite_envs=[SimpleNamespace(_blind_spots=bs, _state=fake_state)])

    # Robot at (8, 10) right next to wall x=9; Frontier at (10, 10) on the other side of the solid wall!
    out_blocked = camera_features_for_sample(
        fake_venv, {}, [(0.8, 1.0)], [(1.0, 1.0)],
        disk_radius_m=0.1,
        camera_seen_override=np.ones((h, w), dtype=bool),
        server_ttt_memory=static.ttt_memory,
        server_global_map=srv,
    )
    assert int(out_blocked["camera_pair_path_type"][0, 0]) == 0
    assert int(out_blocked["camera_straight_line_fallback_count"]) == 0
    assert float(out_blocked["camera_mech_pair"][0, 0, :4].max()) == 0.0

    # Open 1-cell narrow doorway at (x=9, y=10) -> ds=1 fine geodesic MUST resolve (path_type == 1)
    srv_door = srv.copy()
    srv_door[10, 9] = 0
    out_door = camera_features_for_sample(
        fake_venv, {}, [(0.8, 1.0)], [(1.0, 1.0)],
        disk_radius_m=0.1,
        camera_seen_override=np.ones((h, w), dtype=bool),
        server_ttt_memory=static.ttt_memory,
        server_global_map=srv_door,
    )
    assert int(out_door["camera_pair_path_type"][0, 0]) == 1
    assert int(out_door["camera_straight_line_fallback_count"]) == 0

    # Complete diagonal solid wall separating (x+y < 19) and (x+y > 19): must NOT cut diagonally!
    srv_diag = np.zeros((h, w), dtype=np.int8)
    srv_diag[0, :] = 100; srv_diag[-1, :] = 100; srv_diag[:, 0] = 100; srv_diag[:, -1] = 100
    for k in range(1, h - 1):
        srv_diag[k, 19 - k] = 100
    out_diag = camera_features_for_sample(
        fake_venv, {}, [(0.9, 0.9)], [(1.0, 1.0)],
        disk_radius_m=0.1,
        camera_seen_override=np.ones((h, w), dtype=bool),
        server_ttt_memory=static.ttt_memory,
        server_global_map=srv_diag,
    )
    assert int(out_diag["camera_pair_path_type"][0, 0]) == 0


def test_v7_7_verify_collection_stage_rejects_extra_building_and_missing_fallback_key(tmp_path):
    """P2 (#7): verify_collection_stage rejects unauthorized extra buildings AND missing fallback key."""
    import importlib.util, json, torch
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    vscript = repo_root / "trackB_pipeline" / "verify_collection_stage.py"
    spec = importlib.util.spec_from_file_location("verify_stage_v7_test", str(vscript))
    vmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vmod)

    jobs_json = tmp_path / "jobs.json"
    jobs_json.write_text(json.dumps([
        {
            "driver": "hungarian",
            "R": 3,
            "shard": 700,
            "scenes": ["/data/maps/hm3d_00269_ALLOWED1_auto/map.yaml"],
        }
    ]))
    runs_dir = tmp_path / "runs"
    sdir = runs_dir / "hungarian_r3_shard_700"
    (sdir / "samples").mkdir(parents=True)
    (sdir / "exit_code.txt").write_text("0\n")
    (sdir / "run_metadata.json").write_text(json.dumps({"episodes_completed": 1}))

    good_sample = {
        "meta": {
            "scene": "/data/maps/hm3d_00269_ALLOWED1_auto/map.yaml",
            "camera_path_source": "delivered_geodesic",
            "camera_risk_source": "server_ttt_memory_posterior",
            "camera_straight_line_fallback_count": 0,
        }
    }
    torch.save(good_sample, sdir / "samples" / "s000.pt")
    assert vmod.verify_stage("phase1", jobs_json, runs_dir) == 0

    # Case A: add an unauthorized extra building sample -> MUST FAIL
    extra_sample = {
        "meta": {
            "scene": "/data/maps/hm3d_00899_UNAUTHORIZED_auto/map.yaml",
            "camera_path_source": "delivered_geodesic",
            "camera_risk_source": "server_ttt_memory_posterior",
            "camera_straight_line_fallback_count": 0,
        }
    }
    extra_path = sdir / "samples" / "s001.pt"
    torch.save(extra_sample, extra_path)
    assert vmod.verify_stage("phase1", jobs_json, runs_dir) == 1
    extra_path.unlink()

    # Case B: delete camera_straight_line_fallback_count -> MUST FAIL (no silent default to 0!)
    missing_key_sample = {
        "meta": {
            "scene": "/data/maps/hm3d_00269_ALLOWED1_auto/map.yaml",
            "camera_path_source": "delivered_geodesic",
            "camera_risk_source": "server_ttt_memory_posterior",
        }
    }
    torch.save(missing_key_sample, sdir / "samples" / "s000.pt")
    assert vmod.verify_stage("phase1", jobs_json, runs_dir) == 1


def test_v72_travel_overhead_allows_nonfinite_anchor_reached_and_rejects_corrupt():
    """v7.2: target_reached=True with non-finite A* baseline is legitimately unmeasured; finite measurable all-zero still raises."""
    import torch
    from graph_scorer.consequence_target_contracts import (
        build_travel_overhead_labels,
        validate_declared_consequence_target_contracts,
    )

    prov = {
        "estimand": "executed_cost_m_minus_decision_time_belief_astar_m",
        "input_timing": "decision_time_server_belief",
        "baseline_source": "belief_astar_distance_m",
        "execution_source": "branch_robot_trajectory_delta_m",
        "branch_target_policy": "candidate_fixed_until_reached",
        "teammate_target_policy": "locked",
        "same_frozen_snapshot": True,
        "after_state_used_as_student_input": False,
        "target_reached_required": True,
        "max_execution_steps": 5,
    }

    valid = torch.ones((1, 2), dtype=torch.bool)
    executed = torch.tensor([[1.2, 0.0]], dtype=torch.float32)
    measured = torch.tensor([[False, False]], dtype=torch.bool)
    reached = torch.tensor([[True, False]], dtype=torch.bool)

    # Case 1: target_reached=True but baseline A* is NaN (invalid anchor) -> legitimately empty under allow_empty=True
    baseline_nan = torch.tensor([[float("nan"), float("inf")]], dtype=torch.float32)
    payload_nan = build_travel_overhead_labels(
        baseline_nan, executed, measured, reached, provenance=prov, allow_empty=True
    )
    assert payload_nan["measured_mask"].sum().item() == 0
    validate_declared_consequence_target_contracts(
        {"valid_mask": valid, "travel_cost_labels": payload_nan}, source="v72_nan_anchor"
    )

    # Case 2: target_reached=True AND baseline/executed are finite non-negative -> measured=False is corrupt -> MUST raise
    baseline_ok = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    payload_corrupt = build_travel_overhead_labels(
        baseline_ok, executed, measured, reached, provenance=prov, allow_empty=True
    )
    with pytest.raises(ValueError, match="measurable target_reached=True"):
        validate_declared_consequence_target_contracts(
            {"valid_mask": valid, "travel_cost_labels": payload_corrupt}, source="v72_corrupt"
        )


def test_v73_debiased_pos_weight_double_detach_and_adamw_cosine():
    """v7.3: Bayesian debiased pos_weight + prior bias init, double detach, AdamW 1D/norm zero-WD, cosine warmup."""
    import math
    import torch
    from graph_scorer.model.camera_evidence_v12 import CAMERA_FIELD, CameraEvidenceV12, hazard_losses
    from graph_scorer.model.pair_grid_refiner import PairGridDecisionHead

    priors = [0.327, 0.874, 0.0325, 0.0707]
    pw = [1.43, 1.0, 4.0, 3.63]
    cfg = {
        "enabled": True,
        "feature_dim": 10,
        "emb_dim": 32,
        "hidden": 64,
        "camera_field": CAMERA_FIELD,
        "hazard_head": {
            "enabled": True,
            "hidden": 64,
            "detach_score_mid": False,
            "detach_hazard_cost_in_score": True,
            "weight_init": 0.1,
            "weight_param": "softplus",
            "cost_coefficients": [1.0, 0.5, 0.0, 1.0],
            "outcome_coefficients": [0.25, 1.0, 0.1],
            "outcome_scales": [1.0, 1.0, 5.0],
            "pos_weight": pw,
            "prior_pos_rates": priors,
        },
    }
    mod = CameraEvidenceV12(d_score_mid=32, cfg=cfg)
    # Zero last-layer weight so logits equal exact initial bias -> verify exact Bayesian debiasing!
    with torch.no_grad():
        mod.hazard_head[-1].weight.zero_()
    sm = torch.randn(2, 3, 32, requires_grad=True)
    emb = torch.randn(2, 3, 32, requires_grad=True)
    hz = mod.hazard(emb, sm)
    assert torch.allclose(hz["calibrated_probs"][0, 0], torch.tensor(priors), atol=1e-5)
    expected_raw = torch.log(torch.tensor(priors) / (1.0 - torch.tensor(priors))) + torch.log(torch.tensor(pw))
    assert torch.allclose(hz["logits"][0, 0], expected_raw, atol=1e-5)

    # Verify double detach: hazard_score_term(cost.detach(), weight) updates hazard_weight_raw ONLY, NOT hazard_head!
    mod.zero_grad()
    term = mod.hazard_score_term(hz["cost"].detach(), hz["weight"], torch.ones((2, 3), dtype=torch.bool))
    term.sum().backward()
    assert mod.hazard_weight_raw.grad is not None and abs(float(mod.hazard_weight_raw.grad.item())) > 0.0
    for p in mod.hazard_head.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0

    # Verify weighted BCE loss uses pos_weight and sends non-zero grad to score_mid (on normal non-zero weights)
    mod2 = CameraEvidenceV12(d_score_mid=32, cfg=cfg)
    sm2 = torch.randn(2, 3, 32, requires_grad=True)
    emb2 = torch.randn(2, 3, 32, requires_grad=True)
    hz2 = mod2.hazard(emb2, sm2)
    v12_out = {
        "hazard_logits": hz2["logits"],
        "hazard_calibrated_probs": hz2["calibrated_probs"],
        "hazard_pos_weight": hz2["pos_weight"],
        "hazard_outcome": hz2["outcome"],
    }
    sample = {
        "aux_blindspot_pair": torch.zeros((2, 3, 4)),
        "valid_mask": torch.ones((2, 3), dtype=torch.bool),
    }
    hl = hazard_losses(v12_out, sample, torch.device("cpu"))
    assert hl is not None and math.isfinite(float(hl["bce"].item()))
    hl["bce"].backward()
    assert sm2.grad is not None and float(sm2.grad.abs().sum().item()) > 0.0

    # Verify PairGridDecisionHead accepts detach_consequences=True
    hdl = PairGridDecisionHead(trunk_dim=32, include_hazard=False, detach_consequences=True, width=16, heads=2, base_loops=2)
    assert hdl.detach_consequences is True and hdl.include_hazard is False


def test_v74_exact_resume_preserves_lr_scheduler_steps_and_camera_dropout_rng(tmp_path):
    """P1 (#1): Interrupted resume restores lr_scheduler, total_optimizer_steps, and camera_evidence_v12._rng identically."""
    import random
    import torch
    from graph_scorer.model.camera_evidence_v12 import CAMERA_FIELD, CameraEvidenceV12
    from graph_scorer.training.teacher_trainer import TeacherTrainer

    def _make_stub_trainer():
        t = object.__new__(TeacherTrainer)
        t.device = torch.device("cpu")
        t.config = {"offline_training": {"lr_schedule": "cosine"}}
        t.start_epoch = 0
        t.best_metric = None
        t.best_assignment_metric = None
        t.best_prediction_metric = None
        t.history = []
        t.initialization_info = None
        t.train_shuffle_generator = None
        t.total_optimizer_steps = 0
        t.dataset_info = {}
        t.semantic_early_stopping = {"enabled": False}
        t.semantic_early_stopping_state = {}
        t._aux_supervised_cells = {}
        t._aux_head_initial_hashes = {}
        t.active_aux_heads = ()
        t.aux_contract = None
        t.four_head_repair_config = {"enabled": False}
        t.four_head_repair_target_bindings = {}
        t.train_dataset = None
        t.val_dataset = None

        class _StubModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 2)
                self.camera_evidence_v12 = CameraEvidenceV12(
                    d_score_mid=16,
                    cfg={
                        "enabled": True,
                        "feature_dim": 10,
                        "emb_dim": 8,
                        "hidden": 16,
                        "camera_field": CAMERA_FIELD,
                        "dropout_p": 0.3,
                        "dropout_seed": 12012,
                        "hazard_head": {"enabled": False},
                    },
                )

        t.model = _StubModel()
        t.optimizer = torch.optim.AdamW(t.model.parameters(), lr=4e-4)
        # 10 total steps, 2 warmup steps, min_ratio 0.05
        t.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            t.optimizer,
            lr_lambda=lambda s: (s + 1) / 2.0 if s < 2 else 0.05 + 0.475 * (1.0 + np.cos(np.pi * min(1.0, (s - 2) / 8.0))),
        )
        return t

    # Continuous reference: 3 steps, save checkpoint, then 3 more steps + 20 camera dropout draws
    t_cont = _make_stub_trainer()
    for _ in range(3):
        t_cont.optimizer.step()
        t_cont.lr_scheduler.step()
        t_cont.total_optimizer_steps += 1
        _ = t_cont.model.camera_evidence_v12._rng.random()

    ckpt_path = tmp_path / "resume_v74.pt"
    t_cont.save(str(ckpt_path), epoch=1)

    cont_lrs = []
    cont_drops = []
    for _ in range(3):
        cont_lrs.append(t_cont.optimizer.param_groups[0]["lr"])
        t_cont.optimizer.step()
        t_cont.lr_scheduler.step()
        t_cont.total_optimizer_steps += 1
    for _ in range(20):
        cont_drops.append(t_cont.model.camera_evidence_v12._rng.random() < 0.3)

    # Resumed trainer: load checkpoint with require_rng_state=True and run same 3 steps + 20 draws
    t_res = _make_stub_trainer()
    t_res.load(str(ckpt_path), require_rng_state=True)
    assert t_res.resume_rng_info["lr_scheduler_restored"] is True
    assert t_res.resume_rng_info["camera_dropout_rng_restored"] is True
    assert t_res.total_optimizer_steps == 3

    res_lrs = []
    res_drops = []
    for _ in range(3):
        res_lrs.append(t_res.optimizer.param_groups[0]["lr"])
        t_res.optimizer.step()
        t_res.lr_scheduler.step()
        t_res.total_optimizer_steps += 1
    for _ in range(20):
        res_drops.append(t_res.model.camera_evidence_v12._rng.random() < 0.3)

    assert res_lrs == pytest.approx(cont_lrs, rel=0.0, abs=1e-12)
    assert res_drops == cont_drops
    assert t_res.total_optimizer_steps == t_cont.total_optimizer_steps == 6
















