from __future__ import annotations

import argparse

from .env import EntryGraphLiteEnv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    env = EntryGraphLiteEnv(map_yaml=args.map)
    obs = env.reset()
    for t in range(args.steps):
        frontiers = obs["frontiers"]
        if not frontiers:
            break
        obs, reward, _, info = env.step_to_frontier(0)
        attempt = info["attempt"]
        print(
            t,
            len(frontiers),
            reward,
            attempt.reachable,
            attempt.path_length_m,
            attempt.delta_known_cells,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

