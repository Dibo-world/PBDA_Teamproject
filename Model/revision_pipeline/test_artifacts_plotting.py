"""Contract tests for multi-seed reporting, paper tables, figures, and complete gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Model.revision_pipeline.artifacts import (
    EXPECTED_SEEDS,
    EXPECTED_SPLITS,
    build_run_reports,
    verify_and_finalize_run,
)
from Model.revision_pipeline.category_ablation import run_category_ablation
from Model.revision_pipeline.evaluation import K_VALUES, run_final_test_evaluation
from Model.revision_pipeline.inventory import run_inventory_evaluation
from Model.revision_pipeline.model_comparison import run_model_comparison
from Model.revision_pipeline.plotting import generate_run_figures
from Model.revision_pipeline.preprocessing import preprocess_retailrocket, sha256_file
from Model.revision_pipeline.rank import run_rank_training
from Model.revision_pipeline.retrieve import run_retrieval


def _make_two_split_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True)
    rows: list[dict[str, object]] = []
    timestamp = 1_000_000

    # 60 chronological interactions over users {1,2,3,4,5} and items {10..15}.
    # Every user/item has >= 3 interactions (survives k_core=3), every train user
    # retains unobserved items for BPR negative sampling in both 70-10-20 and
    # 80-10-10 splits, and user 5 appears only in the final 10% (cold test user).
    first_70_events = [
        (1, 10, "view"), (1, 11, "addtocart"), (1, 12, "transaction"),
        (1, 10, "addtocart"), (1, 11, "transaction"), (1, 12, "view"),
        (1, 10, "transaction"), (1, 11, "view"), (1, 12, "addtocart"), (1, 10, "view"),
        (2, 11, "view"), (2, 12, "addtocart"), (2, 13, "transaction"),
        (2, 11, "addtocart"), (2, 12, "transaction"), (2, 13, "view"),
        (2, 11, "transaction"), (2, 12, "view"), (2, 13, "addtocart"), (2, 11, "view"),
        (3, 12, "view"), (3, 13, "addtocart"), (3, 14, "transaction"),
        (3, 12, "addtocart"), (3, 13, "transaction"), (3, 14, "view"),
        (3, 12, "transaction"), (3, 13, "view"), (3, 14, "addtocart"),
        (3, 12, "view"), (3, 13, "addtocart"),
        (4, 13, "view"), (4, 14, "addtocart"), (4, 10, "transaction"),
        (4, 13, "addtocart"), (4, 14, "transaction"), (4, 10, "view"),
        (4, 13, "transaction"), (4, 14, "view"), (4, 10, "addtocart"),
        (4, 14, "view"), (4, 10, "addtocart"),
    ]
    mid_70_80_events = [
        (1, 13, "addtocart"), (2, 14, "transaction"), (3, 15, "addtocart"),
        (4, 15, "transaction"), (1, 14, "view"), (2, 15, "view"),
    ]
    mid_80_90_events = [
        (1, 15, "addtocart"), (2, 10, "transaction"), (3, 11, "addtocart"),
        (4, 12, "transaction"), (3, 10, "view"), (4, 11, "view"),
    ]
    last_90_100_events = [
        (1, 15, "transaction"), (2, 10, "addtocart"), (3, 11, "transaction"),
        (5, 10, "addtocart"), (5, 11, "transaction"), (5, 12, "addtocart"),
    ]

    for user_id, item_id, event_type in (
        first_70_events + mid_70_80_events + mid_80_90_events + last_90_100_events
    ):
        rows.append(
            {
                "timestamp": timestamp,
                "visitorid": user_id,
                "itemid": item_id,
                "event": event_type,
                "transactionid": "",
            }
        )
        timestamp += 1_000

    pd.DataFrame(rows).to_csv(raw_dir / "events.csv", index=False)

    props = pd.DataFrame(
        [
            (900_000, 10, "available", "1"),
            (900_000, 11, "available", "0"),
            (900_000, 12, "available", "1"),
            (900_000, 14, "available", "1"),
            (900_000, 15, "available", "0"),
            (900_000, 10, "categoryid", "70"),
            (900_000, 11, "categoryid", "71"),
            (900_000, 12, "categoryid", "72"),
            (900_000, 13, "categoryid", "70"),
            (900_000, 14, "categoryid", "71"),
            (900_000, 15, "categoryid", "72"),
        ],
        columns=["timestamp", "itemid", "property", "value"],
    )
    props.iloc[:5].to_csv(raw_dir / "item_properties_part1.csv", index=False)
    props.iloc[5:].to_csv(raw_dir / "item_properties_part2.csv", index=False)
    pd.DataFrame({"categoryid": [70, 71, 72], "parentid": [0, 0, 0]}).to_csv(
        raw_dir / "category_tree.csv", index=False
    )


def _run_seed_stages(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int,
) -> None:
    run_retrieval(
        processed_root,
        run_id,
        split_config,
        seed=seed,
        device="cpu",
        factors=4,
        als_iterations=2,
        bpr_epochs=2,
        bpr_min_epochs=1,
        bpr_patience=1,
        bpr_batch_size=16,
    )
    run_rank_training(
        processed_root,
        run_id,
        split_config,
        seed=seed,
        embedding_dim=4,
        layers=1,
        batch_size=8,
        max_epochs=1,
        min_epochs=1,
        patience=1,
        device="cpu",
    )
    run_category_ablation(processed_root, run_id, split_config, seed=seed)
    run_model_comparison(processed_root, run_id, split_config, seed=seed)
    run_inventory_evaluation(processed_root, run_id, split_config, seed=seed)
    run_final_test_evaluation(processed_root, run_id, split_config, seed=seed)


def test_reports_figures_and_completion_gate_multi_seed(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_root = tmp_path / "processed"
    run_id = "retailrocket_full_gate_test"
    _make_two_split_raw(raw_dir)
    preprocess_retailrocket(raw_dir, processed_root, run_id=run_id, k_core=3)

    # First run only split 80-10-10, seed 42 -> check single-seed NaN std/CI & failed gate
    _run_seed_stages(processed_root, run_id, "80-10-10", 42)
    reports_dir = build_run_reports(
        processed_root, run_id, split_configs=["80-10-10"], seeds=[42]
    )
    seed_summary_1 = pd.read_csv(reports_dir / "seed_summary.csv")
    assert (seed_summary_1["seed_count"] == 1).all()
    assert seed_summary_1["std"].isna().all()
    assert seed_summary_1["ci_half_width_95"].isna().all()
    assert np.allclose(seed_summary_1["seed_coverage"].to_numpy(), 1 / 3)

    with pytest.raises(ValueError, match="required_splits_complete"):
        verify_and_finalize_run(
            processed_root, run_id, split_configs=["80-10-10"], seeds=[42]
        )
    assert not (processed_root / run_id / "complete.json").exists()

    # Now complete both splits across all 3 seeds (42, 43, 44)
    _run_seed_stages(processed_root, run_id, "80-10-10", 43)
    _run_seed_stages(processed_root, run_id, "80-10-10", 44)
    for seed in EXPECTED_SEEDS:
        _run_seed_stages(processed_root, run_id, "70-10-20", seed)

    # Remove single-split reports so full 2-split x 3-seed report builds cleanly
    # (simulating running report after all splits/seeds are done)
    import shutil

    shutil.rmtree(reports_dir)

    complete_path = verify_and_finalize_run(processed_root, run_id)
    assert complete_path == processed_root / run_id / "complete.json"
    complete_data = json.loads(complete_path.read_text(encoding="utf-8"))
    assert complete_data["complete"] is True
    assert complete_data["split_configs"] == list(EXPECTED_SPLITS)
    assert complete_data["seeds"] == list(EXPECTED_SEEDS)
    assert all(complete_data["gates"].values())

    reports_dir = processed_root / run_id / "reports"
    report_config = json.loads(
        (reports_dir / "report_config.json").read_text(encoding="utf-8")
    )
    assert report_config["seed_coverage"] == pytest.approx(1.0)
    assert report_config["if_absent"] is True
    for filename, digest in report_config["artifacts"].items():
        assert sha256_file(reports_dir / filename) == digest

    expected_report_files = {
        "experiment_metrics.csv",
        "model_comparison.csv",
        "seed_summary.csv",
        "ablation_metrics.csv",
        "category_ablation_metrics.csv",
        "category_ablation_summary.csv",
        "candidate_comparison.csv",
        "inventory_query_metrics.csv",
        "inventory_validation_sensitivity_metrics.csv",
        "paired_inventory_metrics.csv",
        "timing_metrics.csv",
        "run_stage_status.csv",
        "paper_primary_table.csv",
        "paper_k_heatmap_table.csv",
        "paper_seed_table.csv",
        "paper_inventory_query_table.csv",
        "paper_primary_all_catalog_all_users.csv",
        "paper_primary_all_catalog_warm_users.csv",
        "paper_primary_shared_candidate_all_users.csv",
        "paper_primary_shared_candidate_warm_users.csv",
        "paper_k_all_catalog_all_users.csv",
        "paper_k_all_catalog_warm_users.csv",
        "paper_k_shared_candidate_all_users.csv",
        "paper_k_shared_candidate_warm_users.csv",
        "environment.json",
        "requirements.lock.txt",
    }
    assert expected_report_files.issubset(set(report_config["artifacts"]))

    seed_summary_3 = pd.read_csv(reports_dir / "seed_summary.csv")
    assert (seed_summary_3["seed_count"] == 3).all()
    assert seed_summary_3["std"].notna().all()
    assert seed_summary_3["ci_half_width_95"].notna().all()
    assert np.allclose(seed_summary_3["seed_coverage"].to_numpy(), 1.0)

    exp_df = pd.read_csv(reports_dir / "experiment_metrics.csv")
    assert (~exp_df["inventory_enabled"]).all()
    paper_primary = pd.read_csv(reports_dir / "paper_primary_table.csv")
    assert (paper_primary["k"] == 50).all()
    paper_k = pd.read_csv(reports_dir / "paper_k_heatmap_table.csv")
    assert set(paper_k["k"]) == set(K_VALUES)

    figures_dir = processed_root / run_id / "figures"
    fig_manifest = json.loads(
        (figures_dir / "figure_manifest.json").read_text(encoding="utf-8")
    )
    assert fig_manifest["generated_from_csv_only"] is True
    for filename, digest in fig_manifest["artifacts"].items():
        fig_path = figures_dir / filename
        assert fig_path.is_file() and fig_path.stat().st_size > 0
        assert sha256_file(fig_path) == digest
    for prefix in (
        "k_curve_all_catalog_ndcg_all_users",
        "k_curve_shared_candidate_recall_warm_users",
        "ablation_ndcg_all_users",
        "seed_confidence_shared_candidate_ndcg_all_users",
        "inventory_k_curve_ndcg_all_users",
        "inventory_k_curve_recall_warm_users",
        "inventory_paired_difference_ndcg_all_users",
        "validation_inventory_gamma_ndcg_all_users",
    ):
        assert f"{prefix}.png" in fig_manifest["artifacts"]
        assert f"{prefix}.pdf" in fig_manifest["artifacts"]

    # Reuse checks across preprocess, report, figures, and verify
    assert preprocess_retailrocket(raw_dir, processed_root, run_id=run_id, k_core=3) == (
        processed_root / run_id
    )
    assert build_run_reports(processed_root, run_id) == reports_dir
    assert generate_run_figures(processed_root, run_id) == figures_dir
    assert verify_and_finalize_run(processed_root, run_id) == complete_path

    # Tampering detection
    (figures_dir / "ablation_ndcg_all_users.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        generate_run_figures(processed_root, run_id)


def test_verify_gate_accepts_explicit_missing_seeds_reason_and_rejects_if_marker(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    processed_root = tmp_path / "processed"
    run_id = "retailrocket_partial_seed_gate"
    _make_two_split_raw(raw_dir)
    preprocess_retailrocket(raw_dir, processed_root, run_id=run_id, k_core=3)
    for split_cfg in EXPECTED_SPLITS:
        _run_seed_stages(processed_root, run_id, split_cfg, 42)

    with pytest.raises(ValueError, match="seed_schedule_satisfied"):
        verify_and_finalize_run(processed_root, run_id)
    assert not (processed_root / run_id / "complete.json").exists()

    complete_path = verify_and_finalize_run(
        processed_root,
        run_id,
        missing_seeds_reason="unit test single-seed verification",
    )
    assert complete_path.is_file()
    payload = json.loads(complete_path.read_text(encoding="utf-8"))
    assert payload["missing_seeds"] == [43, 44]
    assert payload["missing_seeds_reason"] == "unit test single-seed verification"

    # Planting an IF-named file must fail if_absent gate
    (processed_root / run_id / "isolation_forest_audit.csv").write_text(
        "x\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="if_absent"):
        verify_and_finalize_run(
            processed_root,
            run_id,
            missing_seeds_reason="unit test single-seed verification",
        )


def test_artifacts_and_plotting_contain_no_if_references() -> None:
    import ast

    root = Path(__file__).resolve().parent
    for name in ("artifacts.py", "plotting.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert "IsolationForest" not in src
        tree = ast.parse(src)
        identifiers = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
        } | {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        } | {
            node.arg
            for node in ast.walk(tree)
            if isinstance(node, ast.arg)
        }
        assert "use_if" not in identifiers
        assert "IsolationForest" not in identifiers
    plotting_src = (root / "plotting.py").read_text(encoding="utf-8")
    assert "use_if" not in plotting_src
