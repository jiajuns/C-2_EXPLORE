"""Regression coverage for the controller and its simulated contact referee."""

import math

import numpy as np
import pytest

from st_entrygraph_lite.blind_spots import BlindSpotModel, BlindSpotStatic
from st_entrygraph_lite.env import EntryGraphLiteEnv
from st_entrygraph_lite.maps import MapMeta, PgmMap
from st_entrygraph_lite.planner import PlanResult
from st_entrygraph_lite.ttt_semantic_memory import LearnedSoftV2Memory


SHAPE = (7, 7)
START = (1, 3)
CONTACT = (4, 3)
PATH = PlanResult([(x, START[1]) for x in range(START[0], CONTACT[0] + 1)], 3.0)


def _controller(correction, *, physical_contact=False, memory=None):
    occupied = np.zeros(SHAPE, dtype=np.int8)
    occupied[[0, -1], :] = occupied[:, [0, -1]] = 1
    contact = np.zeros(SHAPE, dtype=bool)
    if physical_contact:
        contact[3, 4:6] = True
    label = np.where(contact, 2, 0).astype(np.uint8)
    return BlindSpotModel(BlindSpotStatic(
        kinds=("drop",),
        correction=correction,
        perception_grid=occupied.copy(),
        planner_constraint=occupied.copy(),
        contact_capable=contact,
        label=label,
        motion_free_component=np.ones(SHAPE, dtype=np.int32),
        vision_mark=np.zeros(SHAPE, dtype=bool),
        camera_stop=occupied.astype(bool),
        camera_hfov_rad=math.pi / 2,
        camera_range_m=4.0,
        camera_num_rays=9,
        contact_patch_cells=2,
        stuck_threshold_m=0.1,
        snap_radius_cells=0,
        hazard_dynamics="realistic",
        ttt_memory=memory,
    ))


def _memory():
    p = np.zeros((1, *SHAPE), dtype=np.float32)
    p[0, 3, 3:7] = 1.0
    count = np.zeros(SHAPE, dtype=np.float32)
    count[3, 3:7] = 20
    return LearnedSoftV2Memory({
        "mean_prob": p,
        "pixel_count": count,
        "ontology_names": ["window_glass_mirror"],
    }, SHAPE, resolution=1.0)


@pytest.mark.parametrize("correction", ["segformer", "learned_soft_v2"])
@pytest.mark.parametrize("has_hazard", [False, True])
def test_visual_brake_requires_observation_but_ignores_physical_truth(correction, has_hazard):
    memory = _memory() if correction == "learned_soft_v2" else None
    model = _controller(correction, physical_contact=has_hazard, memory=memory)
    model.static.vision_mark[3, 4] = True

    assert model.truncate_plan(PATH, 1.0)[2] == ("drop" if has_hazard else None)

    model.camera_seen[3, 4] = True
    prefix, xy, event = model.truncate_plan(PATH, 1.0)
    assert prefix == PlanResult(PATH.path[:-1], 2.0)
    assert (xy, event) == (CONTACT, "vision_stop")


def test_spcr_writes_one_contact_cell_and_uses_visual_class_only():
    memory = _memory()
    model = _controller("learned_soft_v2", physical_contact=True, memory=memory)
    belief = np.zeros(SHAPE, dtype=np.int8)
    model.camera_seen[3, 3] = True
    model.camera_seen[2, 4] = True

    model.mark_contact(belief, CONTACT)
    assert memory.n_propagated_cells == 0
    assert np.argwhere(belief).tolist() == [[3, 4]]

    model.camera_seen[3, 4] = True
    model.mark_contact(belief, CONTACT, vision_stop=True)
    assert memory.n_propagated_cells == 0

    assert model.static.label[3, 4] == 2  # True drop, camera predicts glass.
    assert np.argmax(memory.score_maps_4[3, 4]) == 0
    model.mark_contact(belief, CONTACT)
    assert np.argwhere(belief).tolist() == [[3, 4]]
    assert np.argwhere(memory.propagated_fatal).tolist() == [[3, 3], [3, 4]]
    assert not memory.propagated_drop.any()


def _env(model):
    env = EntryGraphLiteEnv(
        gt_map=PgmMap(
            grid=model.static.planner_constraint,
            meta=MapMeta(
                resolution=1.0, origin_xy=(0.0, 0.0),
                occupied_thresh=0.65, free_thresh=0.196,
            ),
        ),
        init_pose_xy_yaw=(1.5, 3.5, 0.0),
        min_step_time_s=0.5,
        nominal_speed_mps=1.0,
        planner_downsample=1,
    )
    env._blind_spots = model
    env.reset()
    return env


def test_false_and_true_visual_brakes_spend_same_replan_time():
    results = []
    for has_hazard in (False, True):
        model = _controller("segformer", physical_contact=has_hazard)
        model.static.vision_mark[3, 4] = True
        env = _env(model)
        _, _, _, info = env.step_to_position((4.5, 3.5))
        assert model.metrics["vision_stops"] == 1
        assert model.metrics["contact_events"] == 0
        assert model.metrics["vision_stop_time_s"] == 0.5
        results.append((info["attempt"].path_length_m, info["execution_end_time_s"]))
    assert results == [(2.0, 2.5), (2.0, 2.5)]


@pytest.mark.parametrize("budget, contact", [(2.49, False), (2.5, True)])
def test_contact_requires_budget_to_reach_cell_boundary(budget, contact):
    model = _controller("none", physical_contact=True)
    env = _env(model)
    env.step_to_position((4.5, 3.5), step_budget_m=budget)

    assert model.metrics["contact_events"] == contact
    assert model.disabled == contact
    assert (env._state.grid[3, 4] == 1) == contact
    assert env._state.grid[3, 5] != 1
