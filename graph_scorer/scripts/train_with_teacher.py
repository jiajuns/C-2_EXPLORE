#!/usr/bin/env python3
"""Train CollaborativeScorer with offline teacher-supervised dataset."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

from graph_scorer.runtime_paths import default_models_root, ensure_run_dirs, update_run_metadata, write_run_metadata
from graph_scorer.monitoring import JsonlMetricLogger
from graph_scorer.training.teacher_trainer import TeacherTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument(
        "--semantic-target-overlay-dir",
        default=None,
        help=(
            "Sparse label-only overlays that upgrade v1 spatial targets to v2 "
            "without copying or modifying source samples."
        ),
    )
    parser.add_argument(
        "--memory-target-overlay-dir",
        default=None,
        help=(
            "Complete label-only spatial targets rebuilt around current "
            "frontiers for the memory_off arm."
        ),
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override offline_training.num_workers and record it in the checkpoint config.",
    )
    parser.add_argument("--save", default=None)
    parser.add_argument(
        "--restore-per-head-best",
        action="store_true",
        help="After training, splice each per_head_best_metrics head's best-epoch "
        "weights back into the model and save <save>_per_head_best_restored.pt "
        "(the last-epoch checkpoint at --save is kept unchanged).",
    )
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--resume-require-rng-state",
        action="store_true",
        help=(
            "Fail closed unless --resume restores Python, Torch CPU and, for "
            "CUDA training, every CUDA RNG state from the checkpoint."
        ),
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="Initialize model weights only; optimizer, epoch, best metrics and history remain fresh.",
    )
    parser.add_argument(
        "--init-expand-frontier-input",
        action="store_true",
        help="With --init-from, permit exactly the zero-column 19->20 frontier input expansion.",
    )
    parser.add_argument(
        "--init-allow-new-head-prefix",
        action="append",
        default=None,
        help="Permit a new model parameter prefix to remain freshly initialized; repeatable.",
    )
    parser.add_argument(
        "--train-only-head-prefix",
        action="append",
        default=None,
        help=(
            "Freeze all parameters except the listed auxiliary module prefix and build the "
            "optimizer from those parameters only; repeatable. Requires --init-from."
        ),
    )
    parser.add_argument("--save-best", default=None)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--log-json", default=None)
    parser.add_argument("--plot-output", default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--split-by", choices=["episode", "scene"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Hold the train/validation partition fixed while varying --seed for retraining stability.",
    )
    parser.add_argument(
        "--teacher-path-cost-lambda",
        type=float,
        default=None,
        help=(
            "Re-price the rollout_marginal deadline teacher as "
            "coverage - lambda * path_metres before distillation. The collected "
            "teacher scores final union coverage only, so the distilled student "
            "inherits its indifference to path length. 0 keeps the legacy "
            "coverage-only labels bit-exact; overrides "
            "offline_training.teacher_path_cost_lambda."
        ),
    )
    parser.add_argument(
        "--private-score-mode",
        choices=("absolute", "relative_best_active"),
        default=None,
        help=(
            "Override model.private_score_mode. Omit to retain the config; "
            "configs without the field use the bit-compatible absolute mode."
        ),
    )
    parser.add_argument(
        "--private-score-advantage-scale",
        type=float,
        default=None,
        help=(
            "Override the positive tanh advantage bound used by "
            "relative_best_active."
        ),
    )
    parser.add_argument("--allow-running-dataset", action="store_true")
    score_gate = parser.add_mutually_exclusive_group()
    score_gate.add_argument(
        "--require-score-supervision",
        dest="require_score_supervision",
        action="store_true",
        help=(
            "Require effective direct ScoreHead supervision (default)."
        ),
    )
    score_gate.add_argument(
        "--allow-no-score-supervision",
        dest="require_score_supervision",
        action="store_false",
        help="Explicitly allow prediction-head-only ablations with no decision-score loss.",
    )
    parser.set_defaults(require_score_supervision=True)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument(
        "--model-dir",
        default=None,
        help=(
            "Explicit checkpoint directory. Formal matched/multiseed runs "
            "should scope this inside their run root."
        ),
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dashboard-url", default=None, help="Optional dashboard base URL for live event push")
    args = parser.parse_args()
    if args.resume and args.init_from:
        parser.error("--resume and --init-from are mutually exclusive")
    if args.init_expand_frontier_input and not args.init_from:
        parser.error("--init-expand-frontier-input requires --init-from")
    if args.init_allow_new_head_prefix and not args.init_from:
        parser.error("--init-allow-new-head-prefix requires --init-from")
    if args.train_only_head_prefix and not args.init_from:
        parser.error("--train-only-head-prefix requires --init-from")
    if args.resume_require_rng_state and not args.resume:
        parser.error("--resume-require-rng-state requires --resume")
    if args.model_dir is not None and not args.run_dir:
        parser.error("--model-dir requires --run-dir")
    if args.num_workers is not None and int(args.num_workers) < 0:
        parser.error("--num-workers must be non-negative")
    if args.private_score_advantage_scale is not None and (
        not math.isfinite(float(args.private_score_advantage_scale))
        or float(args.private_score_advantage_scale) <= 0.0
    ):
        parser.error(
            "--private-score-advantage-scale must be finite and positive"
        )
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()
    # v12: print every behaviour switch (config + env) at the top of train.log.
    import sys as _sys
    from graph_scorer.training.teacher_trainer import _load_config as _v12_load_config
    from graph_scorer.training.v12_camera import print_switch_report as _v12_report
    _v12_report(_v12_load_config(args.config), argv=_sys.argv, config_path=args.config)
    if args.run_dir:
        run_dir = Path(args.run_dir)
        metrics_path = run_dir / "metrics" / "training_metrics.jsonl"
        checkpoints_dir = run_dir / "checkpoints"
        models_dir = (
            Path(args.model_dir)
            if args.model_dir is not None
            else default_models_root() / run_dir.name
        )
    else:
        run_paths = ensure_run_dirs("training", run_name=args.run_name)
        run_dir = run_paths.run_dir
        metrics_path = run_paths.metrics_dir / "training_metrics.jsonl"
        checkpoints_dir = run_paths.checkpoints_dir
        models_dir = run_paths.models_dir
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        candidate = run_dir / "dataset_ref.txt"
        if candidate.exists():
            dataset_dir = candidate.read_text(encoding="utf-8").strip()
    if not dataset_dir:
        raise ValueError("dataset_dir is required unless run_dir contains dataset_ref.txt")

    write_run_metadata(
        run_dir / "run_metadata.json",
        {
            "run_type": "training",
            "run_dir": str(run_dir),
            "dataset_dir": str(dataset_dir),
            "semantic_target_overlay_dir": args.semantic_target_overlay_dir,
            "memory_target_overlay_dir": args.memory_target_overlay_dir,
            "config": args.config,
            "device": args.device,
            "seed": args.seed,
            "split_seed": args.split_seed,
            "epochs": args.epochs,
            "num_workers": args.num_workers,
            "resume": args.resume,
            "resume_require_rng_state": bool(args.resume_require_rng_state),
            "init_from": args.init_from,
            "init_expand_frontier_input": bool(args.init_expand_frontier_input),
            "init_allow_new_head_prefix": args.init_allow_new_head_prefix,
            "train_only_head_prefix": args.train_only_head_prefix,
            "private_score_mode": args.private_score_mode,
            "private_score_advantage_scale": (
                args.private_score_advantage_scale
            ),
            "require_score_supervision": bool(args.require_score_supervision),
            "model_dir": str(models_dir),
            "status": "training",
        },
    )
    status_logger = JsonlMetricLogger(
        metrics_path,
        dashboard_url=args.dashboard_url,
        run_dir=run_dir,
    )
    status_logger.log_run_status("training", status_message="training started")

    try:
        trainer = TeacherTrainer(
            dataset_dir=dataset_dir,
            config_path=args.config,
            device=args.device,
            val_ratio=args.val_ratio,
            split_by=args.split_by,
            seed=args.seed,
            split_seed=args.split_seed,
            allow_running_dataset=bool(args.allow_running_dataset),
            metrics_path=str(metrics_path),
            dashboard_url=args.dashboard_url,
            run_dir=str(run_dir),
            require_decision_score_supervision=bool(args.require_score_supervision),
            train_only_head_prefixes=args.train_only_head_prefix,
            semantic_target_overlay_dir=args.semantic_target_overlay_dir,
            memory_target_overlay_dir=args.memory_target_overlay_dir,
            num_workers=args.num_workers,
            teacher_path_cost_lambda=args.teacher_path_cost_lambda,
            private_score_mode=args.private_score_mode,
            private_score_advantage_scale=(
                args.private_score_advantage_scale
            ),
        )
        update_run_metadata(
            run_dir / "run_metadata.json",
            {
                "semantic_target_overlay": trainer.dataset_info.get(
                    "semantic_target_overlay"
                ),
                "memory_target_overlay": trainer.dataset_info.get(
                    "memory_target_overlay"
                ),
                "private_score_mode": trainer.private_score_mode,
                "private_score_advantage_scale": (
                    trainer.private_score_advantage_scale
                ),
            },
        )
        if args.resume:
            trainer.load(
                args.resume,
                require_rng_state=bool(args.resume_require_rng_state),
            )
            update_run_metadata(
                run_dir / "run_metadata.json",
                {"resume_rng": dict(trainer.resume_rng_info)},
            )
        if args.init_from:
            init_info = trainer.initialize_from(
                args.init_from,
                expand_frontier_input=bool(args.init_expand_frontier_input),
                allow_new_head_prefixes=args.init_allow_new_head_prefix,
            )
            update_run_metadata(run_dir / "run_metadata.json", {"initialization": init_info})
        default_save = str(models_dir / "model_last.pt")
        default_save_best = str(models_dir / "model_best.pt")
        default_save_best_assignment = str(models_dir / "model_best_assignment.pt")
        default_save_best_prediction = str(models_dir / "model_best_prediction.pt")
        default_save_best_semantic = str(models_dir / "model_best_semantic.pt")
        save_best_semantic = default_save_best_semantic
        save_path = args.save or default_save
        trainer.train(
            epochs=args.epochs,
            save_best=args.save_best or default_save_best,
            save_best_assignment=default_save_best_assignment,
            save_best_prediction=default_save_best_prediction,
            save_best_semantic=save_best_semantic,
            save_every=int(args.save_every),
            latest_path=save_path,
            log_json=args.log_json or str(run_dir / "metrics" / "teacher_train_history.json"),
            plot_output=args.plot_output,
        )
        restored_path = None
        if getattr(args, "restore_per_head_best", False) and trainer.per_head_best_state:
            # The trainer only writes per-head bests to a sidecar; the main
            # checkpoint is the last epoch.  Splice the best tensors back.
            state = trainer.model.state_dict()
            for _prefix, _snap in trainer.per_head_best_state.items():
                for _k, _v in _snap.items():
                    state[_k] = _v.to(device=state[_k].device, dtype=state[_k].dtype)
            trainer.model.load_state_dict(state)
            restored_path = str(Path(save_path).with_name(Path(save_path).stem + "_per_head_best_restored.pt"))
            trainer.save(restored_path)
            logging.info("saved per-head-best restored checkpoint %s (best epochs %s)", restored_path, dict(trainer.per_head_best_epoch))
        completion_metadata = {
            "best_model_path": str(Path(args.save_best or default_save_best)),
            "best_assignment_model_path": default_save_best_assignment,
            "best_prediction_model_path": default_save_best_prediction,
            "latest_model_path": str(save_path),
            "per_head_best_restored_model_path": restored_path,
        }
        if Path(save_best_semantic).exists():
            completion_metadata["best_semantic_model_path"] = (
                save_best_semantic
            )
        if trainer.semantic_early_stopping_enabled:
            completion_metadata.update(
                {
                    "semantic_early_stopping": (
                        trainer._semantic_early_stopping_state()
                    ),
                }
            )
        update_run_metadata(
            run_dir / "run_metadata.json",
            completion_metadata,
        )
        trainer.save(save_path)
        completion_message = (
            trainer.semantic_early_stopping_stop_reason
            if trainer.semantic_early_stopping_stopped
            else "training finished"
        )
        update_run_metadata(
            run_dir / "run_metadata.json",
            {"status": "complete", "status_message": completion_message},
        )
        status_logger.log_run_status(
            "complete", status_message=completion_message
        )
    except Exception as exc:
        update_run_metadata(run_dir / "run_metadata.json", {"status": "failed", "status_message": str(exc)})
        status_logger.log_run_status("failed", status_message=str(exc))
        raise


if __name__ == "__main__":
    main()
