"""Compare selected consequences with uniform feasible random assignments."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch


def _enumerate_feasible_assignments(
    valid_mask: torch.Tensor,
    rows: Sequence[int],
    *,
    max_assignments: int,
) -> list[tuple[int, ...]]:
    choices = [torch.where(valid_mask[row])[0].tolist() for row in rows]
    if any(not row_choices for row_choices in choices):
        return []
    results: list[tuple[int, ...]] = []

    def visit(position: int, used: set[int], current: list[int]) -> None:
        if position == len(rows):
            results.append(tuple(current))
            if len(results) > int(max_assignments):
                raise ValueError(
                    "feasible assignment count exceeds max_assignments; refusing a "
                    "biased truncated random baseline"
                )
            return
        for frontier_idx in choices[position]:
            if frontier_idx in used:
                continue
            used.add(frontier_idx)
            current.append(frontier_idx)
            visit(position + 1, used, current)
            current.pop()
            used.remove(frontier_idx)

    visit(0, set(), [])
    return results


def audit_assignment_against_feasible_random(
    assignments: Mapping[int, int],
    valid_mask: Any,
    consequence_matrices: Mapping[str, Any],
    consequence_metadata: Mapping[str, Mapping[str, Any]],
    *,
    max_assignments: int = 100_000,
    tie_tolerance: float = 1.0e-8,
) -> Dict[str, Any]:
    """Audit one assignment against all collision-free valid assignments.

    Uniform random means uniform over complete feasible one-to-one assignments
    for the same assigned robot rows.  Each consequence is compared in its own
    physical unit and direction; no arbitrary cross-head scalar is formed.
    """

    mask = torch.as_tensor(valid_mask).detach().cpu().to(dtype=torch.bool)
    if mask.dim() != 2:
        raise ValueError(f"valid_mask must be [N, M], got {tuple(mask.shape)}")
    rows = sorted(
        int(row)
        for row, frontier in assignments.items()
        if int(frontier) >= 0
    )
    if not rows:
        return {
            "available": False,
            "reason": "no_assigned_rows",
            "uniform_over": "complete_feasible_one_to_one_assignments",
            "consequences": {},
        }
    for row in rows:
        if row < 0 or row >= mask.shape[0]:
            raise ValueError(f"assigned robot row {row} is outside valid_mask")
        frontier = int(assignments[row])
        if frontier < 0 or frontier >= mask.shape[1] or not bool(mask[row, frontier]):
            raise ValueError(f"chosen assignment ({row}, {frontier}) is not valid")
    chosen_tuple = tuple(int(assignments[row]) for row in rows)
    if len(set(chosen_tuple)) != len(chosen_tuple):
        raise ValueError("chosen assignment is not one-to-one")

    feasible = _enumerate_feasible_assignments(
        mask,
        rows,
        max_assignments=int(max_assignments),
    )
    if chosen_tuple not in feasible:
        raise ValueError("chosen assignment is absent from feasible assignment set")
    if not feasible:
        return {
            "available": False,
            "reason": "no_complete_feasible_assignment",
            "uniform_over": "complete_feasible_one_to_one_assignments",
            "consequences": {},
        }

    shape = tuple(mask.shape)
    consequences: Dict[str, Any] = {}
    for name, raw_matrix in consequence_matrices.items():
        if name not in consequence_metadata:
            raise KeyError(f"missing consequence metadata for {name!r}")
        matrix = torch.as_tensor(raw_matrix).detach().cpu().to(dtype=torch.float32)
        if tuple(matrix.shape) != shape:
            raise ValueError(
                f"consequence {name} shape {tuple(matrix.shape)} != {shape}"
            )
        if not bool(torch.isfinite(matrix[mask]).all()):
            raise ValueError(f"consequence {name} is non-finite on valid candidates")
        metadata = consequence_metadata[name]
        direction = str(metadata.get("direction", ""))
        if direction not in {"higher_is_better", "lower_is_better"}:
            raise ValueError(f"invalid direction for consequence {name}: {direction!r}")

        totals = torch.tensor(
            [
                sum(
                    float(matrix[row, frontier].item())
                    for row, frontier in zip(rows, candidate)
                )
                for candidate in feasible
            ],
            dtype=torch.float64,
        )
        chosen_total = sum(
            float(matrix[row, frontier].item())
            for row, frontier in zip(rows, chosen_tuple)
        )
        chosen_tensor = torch.tensor(chosen_total, dtype=torch.float64)
        tied = torch.isclose(
            totals,
            chosen_tensor,
            atol=float(tie_tolerance),
            rtol=0.0,
        )
        if direction == "higher_is_better":
            strictly_worse = totals < chosen_tensor - float(tie_tolerance)
            best = float(totals.max().item())
            directional_advantage = chosen_total - float(totals.mean().item())
        else:
            strictly_worse = totals > chosen_tensor + float(tie_tolerance)
            best = float(totals.min().item())
            directional_advantage = float(totals.mean().item()) - chosen_total
        percentile = (
            float(strictly_worse.sum().item()) + 0.5 * float(tied.sum().item())
        ) / float(totals.numel())
        consequences[str(name)] = {
            "unit": str(metadata.get("unit", "unknown")),
            "direction": direction,
            "assigned_robot_count": len(rows),
            "chosen_team_total": chosen_total,
            "uniform_random_mean": float(totals.mean().item()),
            "uniform_random_std": float(totals.std(unbiased=False).item()),
            "uniform_random_best": best,
            "chosen_directional_advantage_over_random_mean": directional_advantage,
            "chosen_percentile_vs_uniform_feasible_assignment": percentile,
        }

    return {
        "available": bool(consequences),
        "uniform_over": "complete_feasible_one_to_one_assignments",
        "feasible_assignment_count": len(feasible),
        "assigned_rows": rows,
        "consequences": consequences,
    }


def summarize_feasible_random_audits(
    audits: Sequence[Mapping[str, Any]],
    *,
    min_decisions: int = 30,
    min_groups: int = 3,
    bootstrap_samples: int = 2_000,
    bootstrap_seed: int = 1,
) -> Dict[str, Any]:
    """Aggregate per-decision random percentiles with paired bootstrap CIs."""

    by_name: Dict[str, list[tuple[Mapping[str, Any], Any]]] = {}
    for audit in audits:
        if not bool(audit.get("available")):
            continue
        for name, item in (audit.get("consequences") or {}).items():
            by_name.setdefault(str(name), []).append((item, audit.get("group_id")))

    reports: Dict[str, Any] = {}
    for offset, (name, grouped_items) in enumerate(sorted(by_name.items())):
        items = [item for item, _group in grouped_items]
        percentiles = torch.tensor(
            [
                float(item["chosen_percentile_vs_uniform_feasible_assignment"])
                for item in items
            ],
            dtype=torch.float64,
        )
        advantages = torch.tensor(
            [
                float(item["chosen_directional_advantage_over_random_mean"])
                for item in items
            ],
            dtype=torch.float64,
        )
        group_ids = [group for _item, group in grouped_items]
        use_group_bootstrap = bool(group_ids) and all(
            group is not None for group in group_ids
        )
        if use_group_bootstrap:
            grouped_values: Dict[str, list[float]] = {}
            for (item, group) in grouped_items:
                grouped_values.setdefault(str(group), []).append(
                    float(item["chosen_percentile_vs_uniform_feasible_assignment"])
                )
            bootstrap_values = torch.tensor(
                [
                    sum(values) / float(len(values))
                    for _group, values in sorted(grouped_values.items())
                ],
                dtype=torch.float64,
            )
            group_count = len(grouped_values)
            bootstrap_unit = "group"
        else:
            bootstrap_values = percentiles
            group_count = 0
            bootstrap_unit = "decision"
        generator = torch.Generator().manual_seed(int(bootstrap_seed) + offset)
        if bootstrap_values.numel() and int(bootstrap_samples) > 0:
            indices = torch.randint(
                int(bootstrap_values.numel()),
                (int(bootstrap_samples), int(bootstrap_values.numel())),
                generator=generator,
            )
            boot_means = bootstrap_values[indices].mean(dim=1)
            ci = torch.quantile(
                boot_means,
                torch.tensor([0.025, 0.975], dtype=boot_means.dtype),
            )
            ci_low, ci_high = float(ci[0].item()), float(ci[1].item())
        else:
            ci_low = ci_high = float("nan")
        enough = int(percentiles.numel()) >= int(min_decisions)
        groups_enough = (not use_group_bootstrap) or group_count >= int(min_groups)
        proven = enough and groups_enough and ci_low > 0.5
        reports[name] = {
            "decision_count": int(percentiles.numel()),
            "group_count": int(group_count),
            "bootstrap_unit": bootstrap_unit,
            "unit": str(items[0].get("unit", "unknown")),
            "direction": str(items[0].get("direction", "unknown")),
            "mean_selected_percentile": float(percentiles.mean().item()),
            "selected_percentile_std": float(
                percentiles.std(unbiased=False).item()
            ),
            "bootstrap_95ci": {"low": ci_low, "high": ci_high},
            "mean_directional_advantage_over_random": float(advantages.mean().item()),
            "fraction_above_random_median": float((percentiles > 0.5).float().mean()),
            "requirements": {
                "decision_count_sufficient": enough,
                "group_count_sufficient": groups_enough,
                "bootstrap_ci_strictly_above_random_0_5": ci_low > 0.5,
            },
            "verdict": "BETTER_THAN_RANDOM" if proven else "NOT_PROVEN",
        }
    return {
        "random_null_mean_percentile": 0.5,
        "min_decisions": int(min_decisions),
        "min_groups": int(min_groups),
        "bootstrap_samples": int(bootstrap_samples),
        "consequences": reports,
        "all_reported_consequences_better_than_random": bool(reports)
        and all(item["verdict"] == "BETTER_THAN_RANDOM" for item in reports.values()),
    }
