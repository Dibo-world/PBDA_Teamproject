"""Command-line entry point for the revision pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__:
    from .preprocessing import preprocess_retailrocket
else:
    from preprocessing import preprocess_retailrocket


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "retailrocket" / "raw"
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "retailrocket" / "processed"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproducible recommendation experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)
    preprocess = subparsers.add_parser("preprocess", help="run Retailrocket preprocessing and splits")
    preprocess.add_argument("--run-id")
    preprocess.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    preprocess.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    preprocess.add_argument("--k-core", type=int, default=3)

    retrieve = subparsers.add_parser(
        "retrieve",
        help="train ALS/BPR, select validation checkpoints, and build candidates",
    )
    retrieve.add_argument("--run-id", required=True)
    retrieve.add_argument(
        "--split-config", required=True, choices=("80-10-10", "70-10-20")
    )
    retrieve.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    retrieve.add_argument("--seed", type=int, default=42)
    retrieve.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    retrieve.add_argument("--factors", type=int, default=128)
    retrieve.add_argument("--als-iterations", type=int, default=256)
    retrieve.add_argument("--bpr-epochs", type=int, default=128)
    retrieve.add_argument("--bpr-min-epochs", type=int, default=20)
    retrieve.add_argument("--bpr-patience", type=int, default=10)
    retrieve.add_argument("--bpr-batch-size", type=int, default=65_536)
    retrieve.add_argument(
        "--bpr-negative-sampler",
        choices=("uniform", "popularity"),
        default="popularity",
    )

    rank = subparsers.add_parser(
        "rank-train",
        help="train LightGCN loss and graph variants from Retrieve candidates",
    )
    rank.add_argument("--run-id", required=True)
    rank.add_argument(
        "--split-config", required=True, choices=("80-10-10", "70-10-20")
    )
    rank.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    rank.add_argument("--seed", type=int, default=42)
    rank.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    rank.add_argument("--embedding-dim", type=int, default=64)
    rank.add_argument("--layers", type=int, default=3)
    rank.add_argument("--edge-dropout", type=float, default=0.1)
    rank.add_argument("--learning-rate", type=float, default=0.001)
    rank.add_argument("--batch-size", type=int, default=8192)
    rank.add_argument("--max-epochs", type=int, default=200)
    rank.add_argument("--min-epochs", type=int, default=20)
    rank.add_argument("--patience", type=int, default=30)

    category_ablation = subparsers.add_parser(
        "category-ablation",
        help="evaluate paired validation metrics for category graph variants",
    )
    category_ablation.add_argument("--run-id", required=True)
    category_ablation.add_argument(
        "--split-config", required=True, choices=("80-10-10", "70-10-20")
    )
    category_ablation.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    category_ablation.add_argument("--seed", type=int, default=42)

    model_compare = subparsers.add_parser(
        "model-compare",
        help="compare five models on validation all-catalog and shared-candidate protocols",
    )
    model_compare.add_argument("--run-id", required=True)
    model_compare.add_argument(
        "--split-config", required=True, choices=("80-10-10", "70-10-20")
    )
    model_compare.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    model_compare.add_argument("--seed", type=int, default=42)

    inventory_eval = subparsers.add_parser(
        "inventory-eval",
        help="evaluate event-time as-of inventory on/off and gamma sensitivity",
    )
    inventory_eval.add_argument("--run-id", required=True)
    inventory_eval.add_argument(
        "--split-config", required=True, choices=("80-10-10", "70-10-20")
    )
    inventory_eval.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    inventory_eval.add_argument("--seed", type=int, default=42)

    final_test = subparsers.add_parser(
        "final-test",
        help="evaluate locked validation-selected models once on test.csv",
    )
    final_test.add_argument("--run-id", required=True)
    final_test.add_argument(
        "--split-config", required=True, choices=("80-10-10", "70-10-20")
    )
    final_test.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    final_test.add_argument("--seed", type=int, default=42)

    report = subparsers.add_parser(
        "report",
        help="aggregate multi-split/multi-seed CSVs, paper tables, and figures",
    )
    report.add_argument("--run-id", required=True)
    report.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    report.add_argument(
        "--split-configs", nargs="+", choices=("80-10-10", "70-10-20")
    )
    report.add_argument("--seeds", nargs="+", type=int)
    report.add_argument("--skip-figures", action="store_true")

    verify = subparsers.add_parser(
        "verify",
        help="verify all completion gates and write complete.json",
    )
    verify.add_argument("--run-id", required=True)
    verify.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    verify.add_argument(
        "--split-configs",
        nargs="+",
        choices=("80-10-10", "70-10-20"),
        default=["80-10-10", "70-10-20"],
    )
    verify.add_argument("--seeds", nargs="+", type=int)
    verify.add_argument("--missing-seeds-reason")

    run_all = subparsers.add_parser(
        "run-all",
        help="orchestrate full end-to-end pipeline execution with stage reuse",
    )
    run_all.add_argument(
        "--phase", choices=("base", "tuned"), default="base"
    )
    run_all.add_argument("--run-id", required=True)
    run_all.add_argument("--baseline-run-id")
    run_all.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    run_all.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    run_all.add_argument(
        "--split-configs", nargs="+", choices=("80-10-10", "70-10-20")
    )
    run_all.add_argument("--seeds", nargs="+", type=int)
    run_all.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    run_all.add_argument("--config", type=Path)
    run_all.add_argument("--missing-seeds-reason")
    run_all.add_argument("--skip-figures", action="store_true")
    run_all.add_argument("--skip-verify", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "preprocess":
        output = preprocess_retailrocket(
            args.raw_dir,
            args.processed_root,
            run_id=args.run_id,
            k_core=args.k_core,
        )
        print(f"Preprocessing complete: {output}")
        return 0
    if args.command == "retrieve":
        if __package__:
            from .retrieve import run_retrieval
        else:
            from retrieve import run_retrieval
        output = run_retrieval(
            args.processed_root,
            args.run_id,
            args.split_config,
            seed=args.seed,
            device=args.device,
            factors=args.factors,
            als_iterations=args.als_iterations,
            bpr_epochs=args.bpr_epochs,
            bpr_min_epochs=args.bpr_min_epochs,
            bpr_patience=args.bpr_patience,
            bpr_batch_size=args.bpr_batch_size,
            bpr_negative_sampler=args.bpr_negative_sampler,
        )
        print(f"Retrieve complete: {output}")
        return 0
    if args.command == "rank-train":
        if __package__:
            from .rank import run_rank_training
        else:
            from rank import run_rank_training
        outputs = run_rank_training(
            args.processed_root,
            args.run_id,
            args.split_config,
            seed=args.seed,
            embedding_dim=args.embedding_dim,
            layers=args.layers,
            edge_dropout=args.edge_dropout,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            min_epochs=args.min_epochs,
            patience=args.patience,
            device=args.device,
        )
        for output in outputs:
            print(f"Rank complete: {output}")
        return 0
    if args.command == "category-ablation":
        if __package__:
            from .category_ablation import run_category_ablation
        else:
            from category_ablation import run_category_ablation
        output = run_category_ablation(
            args.processed_root,
            args.run_id,
            args.split_config,
            seed=args.seed,
        )
        print(f"Category ablation complete: {output}")
        return 0
    if args.command == "model-compare":
        if __package__:
            from .model_comparison import run_model_comparison
        else:
            from model_comparison import run_model_comparison
        output = run_model_comparison(
            args.processed_root,
            args.run_id,
            args.split_config,
            seed=args.seed,
        )
        print(f"Model comparison complete: {output}")
        return 0
    if args.command == "inventory-eval":
        if __package__:
            from .inventory import run_inventory_evaluation
        else:
            from inventory import run_inventory_evaluation
        output = run_inventory_evaluation(
            args.processed_root,
            args.run_id,
            args.split_config,
            seed=args.seed,
        )
        print(f"Inventory evaluation complete: {output}")
        return 0
    if args.command == "final-test":
        if __package__:
            from .evaluation import run_final_test_evaluation
        else:
            from evaluation import run_final_test_evaluation
        output = run_final_test_evaluation(
            args.processed_root,
            args.run_id,
            args.split_config,
            seed=args.seed,
        )
        print(f"Final test evaluation complete: {output}")
        return 0
    if args.command == "report":
        if __package__:
            from .artifacts import build_run_reports
            from .plotting import generate_run_figures
        else:
            from artifacts import build_run_reports
            from plotting import generate_run_figures
        reports_dir = build_run_reports(
            args.processed_root,
            args.run_id,
            split_configs=args.split_configs,
            seeds=args.seeds,
        )
        print(f"Run reports complete: {reports_dir}")
        if not args.skip_figures:
            figures_dir = generate_run_figures(args.processed_root, args.run_id)
            print(f"Figures complete: {figures_dir}")
        return 0
    if args.command == "verify":
        if __package__:
            from .artifacts import verify_and_finalize_run
        else:
            from artifacts import verify_and_finalize_run
        complete_path = verify_and_finalize_run(
            args.processed_root,
            args.run_id,
            split_configs=args.split_configs,
            seeds=args.seeds,
            missing_seeds_reason=args.missing_seeds_reason,
        )
        print(f"Complete gate passed: {complete_path}")
        return 0
    if args.command == "run-all":
        if __package__:
            from .runner import run_all_pipeline
        else:
            from runner import run_all_pipeline
        summary = run_all_pipeline(
            args.raw_dir,
            args.processed_root,
            args.run_id,
            phase=args.phase,
            baseline_run_id=args.baseline_run_id,
            split_configs=args.split_configs,
            seeds=args.seeds,
            device=args.device,
            config_path=args.config,
            missing_seeds_reason=args.missing_seeds_reason,
            skip_verify=args.skip_verify,
            skip_figures=args.skip_figures,
            cli_argv=sys.argv,
        )
        print(
            f"Run-all ({summary['phase']}) complete: {summary['run_dir']} "
            f"(elapsed={summary['total_elapsed_seconds']:.2f}s)"
        )
        if summary["complete_path"] is not None:
            print(f"Complete gate passed: {summary['complete_path']}")
        return 0
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
