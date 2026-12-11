from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from simulation_habitat import LiteRLExploreEnv, make_lite_rl_explore_env


@dataclass(frozen=True)
class EnvBranchConfig:
    env_kwargs: Dict[str, Any]
    with_vision: bool
    robot_names: Sequence[str]
    rollout_mode: str
    step_seconds: float
    rollout_distance_m: float
    initial_poses: Optional[Sequence[Tuple[float, float, float]] | Mapping[str, Tuple[float, float, float]]] = None
    last_update_time: float = 0.0
    base_station_xy: Tuple[float, float] = (0.0, 0.0)


def branch_config_from_lite_env(
    env: LiteRLExploreEnv,
    *,
    rollout_mode: str,
    step_seconds: float,
    rollout_distance_m: float,
    initial_poses: Optional[Sequence[Tuple[float, float, float]] | Mapping[str, Tuple[float, float, float]]] = None,
) -> EnvBranchConfig:
    visual_env = getattr(env, "visual_env", None)
    map_yaml = getattr(visual_env, "_map_yaml", None)
    return EnvBranchConfig(
        env_kwargs={
            "num_agents": int(getattr(env, "agent_num", len(getattr(env, "robot_names", [])))),
            "map_yaml": map_yaml,
        },
        with_vision=False,
        robot_names=tuple(getattr(env, "robot_names", [])),
        rollout_mode=rollout_mode,
        step_seconds=float(step_seconds),
        rollout_distance_m=float(rollout_distance_m),
        initial_poses=initial_poses,
        last_update_time=float(getattr(env, "_last_update_time", 0.0) or 0.0),
        base_station_xy=tuple(float(v) for v in getattr(env, "_base_station_xy", (0.0, 0.0))),
    )


def make_lite_branch_env(env_kwargs: Dict[str, Any], with_vision: bool) -> LiteRLExploreEnv:
    if with_vision:
        raise ValueError("make_lite_branch_env only supports with_vision=False")
    lite_kwargs = {"num_agents": int(env_kwargs.get("num_agents", 2))}
    if env_kwargs.get("map_yaml") is not None:
        lite_kwargs["map_yaml"] = env_kwargs.get("map_yaml")
    return make_lite_rl_explore_env(**lite_kwargs)


def replay_target_sequence(
    env: Any,
    robot_names: Sequence[str],
    target_sequence: Sequence[Mapping[str, Optional[Tuple[float, float]]]],
    *,
    step_fn: Callable[[Any, Mapping[str, Any], str, float, float], Any],
    rollout_mode: str,
    step_seconds: float,
    rollout_distance_m: float,
) -> None:
    for target_map in target_sequence:
        replay_map = {name: target_map.get(name) for name in robot_names}
        step_fn(
            env,
            replay_map,
            rollout_mode,
            step_seconds,
            rollout_distance_m,
        )


def build_branch_env(
    branch_cfg: EnvBranchConfig,
    *,
    make_env_fn: Callable[[Dict[str, Any], bool], Any],
    step_fn: Callable[[Any, Mapping[str, Any], str, float, float], Any],
    executed_targets: Sequence[Mapping[str, Optional[Tuple[float, float]]]],
    action_prefix: Sequence[Mapping[str, Optional[Tuple[float, float]]]] = (),
    state_snapshot: Optional[Dict[str, Any]] = None,
    root_env: Optional[Any] = None,
) -> Any:
    """Build a branch env for evaluation or tree search.

    When ``root_env`` is provided (preferred), it is forked — no map file is
    read and no history is replayed. Falls back to ``make_env_fn + restore``
    when no root_env is available.
    """
    if root_env is not None and hasattr(root_env, "fork"):
        env = root_env.fork()
        pass  # _lightweight_branch set externally
    else:
        env = make_env_fn(branch_cfg.env_kwargs, with_vision=branch_cfg.with_vision)
        if state_snapshot is not None and hasattr(env, "restore_state"):
            env.restore_state(state_snapshot)
        else:
            if branch_cfg.initial_poses is not None:
                env.reset(poses_xy_yaw=branch_cfg.initial_poses)
            else:
                env.reset()
            env._last_update_time = float(branch_cfg.last_update_time)
            env._base_station_xy = tuple(float(v) for v in branch_cfg.base_station_xy)
            replay_target_sequence(
                env,
                branch_cfg.robot_names,
                executed_targets,
                step_fn=step_fn,
                rollout_mode=branch_cfg.rollout_mode,
                step_seconds=branch_cfg.step_seconds,
                rollout_distance_m=branch_cfg.rollout_distance_m,
            )
    replay_target_sequence(
        env,
        branch_cfg.robot_names,
        action_prefix,
        step_fn=step_fn,
        rollout_mode=branch_cfg.rollout_mode,
        step_seconds=branch_cfg.step_seconds,
        rollout_distance_m=branch_cfg.rollout_distance_m,
    )
    return env
