"""Contract tests for shared ranking metrics and final test evaluation."""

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

from Model.revision_pipeline.evaluation import (
    FINAL_TEST_STAGE_VERSION,
    K_VALUES,
    MODEL_NAMES,
    PROTOCOLS,
    TIDY_METRIC_COLUMNS,
    TIMING_COLUMNS,
    aggregate_entity_metrics,
    compute_ranking_metrics_for_entity,
    run_final_test_evaluation,
)
from Model.revision_pipeline.inventory import run_inventory_evaluation
from Model.revision_pipeline.model_comparison import run_model_comparison
from Model.revision_pipeline.preprocessing import (
    PREPROCESS_STAGE_VERSION,
    _verify_reusable_artifact_directory,
    sha256_file,
)
from Model.revision_pipeline.rank import run_rank_training
from Model.revision_pipeline.retrieve import RETRIEVE_STAGE_VERSION


def _interactions(rows: list[tuple[int, int, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": index,
                "timestamp": timestamp,
                "user_id": user_id,
                "item_id": item_id,
                "event_type": event_type,
            }
            for index, (timestamp, user_id, item_id, event_type) in enumerate(rows)
        ],
        columns=["event_id", "timestamp", "user_id", "item_id", "event_type"],
    )


def _write_embeddings(
    path: Path,
    entity_column: str,
    ids: list[int],
    values: list[list[float]],
) -> None:
    frame = pd.DataFrame(
        values,
        columns=[f"factor_{index:03d}" for index in range(len(values[0]))],
    )
    frame.insert(0, entity_column, ids)
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.9g")


def _make_full_run(root: Path) -> tuple[Path, str]:
    run_id = "retailrocket_final_test_contract"
    run_dir = root / run_id
    split_dir = run_dir / "split_80-10-10"
    retrieve_dir = split_dir / "retrieve" / "seed_42"
    retrieve_dir.mkdir(parents=True)

    train = _interactions(
        [
            (10, 1, 10, "view"),
            (20, 1, 11, "addtocart"),
            (30, 2, 11, "view"),
            (40, 2, 12, "transaction"),
            (50, 2, 13, "view"),
        ]
    )
    validation = _interactions(
        [
            (100, 1, 12, "addtocart"),
            (110, 2, 10, "transaction"),
            (120, 3, 10, "transaction"),
        ]
    )
    test = _interactions(
        [
            (200, 1, 10, "addtocart"),
            (210, 1, 11, "transaction"),
            (250, 2, 12, "transaction"),
            (260, 4, 10, "transaction"),
        ]
    )
    train.to_csv(split_dir / "train.csv", index=False)
    validation.to_csv(split_dir / "validation.csv", index=False)
    test.to_csv(split_dir / "test.csv", index=False)

    inventory_path = run_dir / "inventory_history.csv"
    pd.DataFrame(
        [
            (190, 10, 1, "available", "1", "item_properties_part1.csv", 0),
            (200, 11, 0, "unavailable", "0", "item_properties_part1.csv", 1),
            (150, 12, pd.NA, "unknown", "bad_val", "item_properties_part1.csv", 2),
        ],
        columns=[
            "timestamp",
            "item_id",
            "available",
            "availability_status",
            "raw_value",
            "source_file",
            "source_row_index",
        ],
    ).to_csv(inventory_path, index=False)

    category_path = run_dir / "category_history.csv"
    pd.DataFrame(
        [
            (1, 10, 7, "7", "properties.csv", 0),
            (2, 11, 8, "8", "properties.csv", 1),
            (3, 12, 9, "9", "properties.csv", 2),
            (4, 13, 7, "7", "properties.csv", 3),
        ],
        columns=[
            "timestamp",
            "item_id",
            "category_id",
            "raw_value",
            "source_file",
            "source_row_index",
        ],
    ).to_csv(category_path, index=False)

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "stage_version": PREPROCESS_STAGE_VERSION,
                "artifacts": {
                    "category_history.csv": sha256_file(category_path),
                    "inventory_history.csv": sha256_file(inventory_path),
                    "split_80-10-10/train.csv": sha256_file(split_dir / "train.csv"),
                    "split_80-10-10/validation.csv": sha256_file(
                        split_dir / "validation.csv"
                    ),
                    "split_80-10-10/test.csv": sha256_file(split_dir / "test.csv"),
                },
            }
        ),
        encoding="utf-8",
    )

    als_users = [[1.0, 0.0], [0.0, 1.0]]
    bpr_users = [[0.9, 0.1], [0.1, 0.9]]
    als_items = [[0.85, 0.1], [1.0, 0.1], [0.2, 0.9], [0.3, 0.8]]
    bpr_items = [[0.8, 0.2], [0.95, 0.15], [0.25, 0.85], [0.3, 0.7]]
    item_ids = [10, 11, 12, 13]
    embedding_specs = (
        ("als_user_embeddings.csv", "user_id", [1, 2], als_users),
        ("als_item_embeddings.csv", "item_id", item_ids, als_items),
        ("bpr_user_embeddings.csv", "user_id", [1, 2], bpr_users),
        ("bpr_item_embeddings.csv", "item_id", item_ids, bpr_items),
    )
    for filename, entity_column, ids, values in embedding_specs:
        _write_embeddings(retrieve_dir / filename, entity_column, ids, values)

    als_vectors = {u: np.asarray(v) for u, v in zip([1, 2], als_users)}
    bpr_vectors = {u: np.asarray(v) for u, v in zip([1, 2], bpr_users)}
    als_item_vectors = {i: np.asarray(v) for i, v in zip(item_ids, als_items)}
    bpr_item_vectors = {i: np.asarray(v) for i, v in zip(item_ids, bpr_items)}
    candidates = pd.DataFrame(
        [
            (
                user_id,
                item_id,
                float(als_vectors[user_id] @ als_item_vectors[item_id]),
                float(bpr_vectors[user_id] @ bpr_item_vectors[item_id]),
            )
            for user_id in (1, 2)
            for item_id in item_ids
        ],
        columns=["user_id", "item_id", "als_score", "bpr_score"],
    )
    candidate_path = retrieve_dir / "als_bpr_candidates_union.csv"
    candidates.to_csv(candidate_path, index=False, lineterminator="\n", float_format="%.9g")

    retrieve_artifacts = {
        filename: sha256_file(retrieve_dir / filename)
        for filename, _, _, _ in embedding_specs
    }
    retrieve_artifacts["als_bpr_candidates_union.csv"] = sha256_file(candidate_path)
    (retrieve_dir / "model_config.json").write_text(
        json.dumps(
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": "80-10-10",
                "seed": 42,
                "stage_version": RETRIEVE_STAGE_VERSION,
                "model_parameters": {"default_union_k": 500},
                "environment": {"device": "cpu"},
                "timing_seconds": {
                    "als_fit_and_checkpoint_selection": 1.2,
                    "bpr_fit_and_early_stopping": 0.8,
                    "validation_candidate_analysis_and_csv": 0.2,
                },
                "created_at_utc": "2026-11-28T00:00:00+00:00",
                "training_inputs": {
                    "sha256": {
                        "train.csv": sha256_file(split_dir / "train.csv"),
                        "validation.csv": sha256_file(split_dir / "validation.csv"),
                        "preprocessing_manifest.json": sha256_file(manifest_path),
                    }
                },
                "artifacts": retrieve_artifacts,
            }
        ),
        encoding="utf-8",
    )
    return root, run_id


def test_shared_metric_helpers_match_exact_formulas() -> None:
    metrics = compute_ranking_metrics_for_entity(
        np.asarray([10, 20, 30], dtype=np.int64), {20, 30}, cutoffs=(5, 50)
    )
    expected_dcg = 1.0 / np.log2(3.0) + 1.0 / np.log2(4.0)
    expected_idcg = 1.0 / np.log2(2.0) + 1.0 / np.log2(3.0)
    assert metrics[5]["ndcg"] == pytest.approx(expected_dcg / expected_idcg)
    assert metrics[5]["recall"] == pytest.approx(1.0)
    assert metrics[5]["precision"] == pytest.approx(2.0 / 5.0)
    assert metrics[5]["hit_ratio"] == 1.0
    assert metrics[5]["mrr"] == pytest.approx(0.5)
    assert metrics[5]["map"] == pytest.approx((0.5 + 2.0 / 3.0) / 2.0)

    empty = compute_ranking_metrics_for_entity(
        np.empty(0, dtype=np.int64), {10}, cutoffs=(5, 50)
    )
    assert all(value == 0.0 for value in empty[50].values())

    with pytest.raises(ValueError, match="at least one relevant item"):
        compute_ranking_metrics_for_entity(np.asarray([10]), set())

    aggregated = aggregate_entity_metrics(
        {1: metrics, 2: empty},
        {1: np.asarray([10, 20, 30]), 2: np.empty(0, dtype=np.int64)},
        [1, 2],
        catalog_size=10,
        cutoffs=(5, 50),
        candidate_recalls={1: 1.0, 2: 0.0},
    )
    assert aggregated[5]["ndcg"] == pytest.approx(metrics[5]["ndcg"] / 2.0)
    assert aggregated[5]["coverage"] == pytest.approx(3.0 / 10.0)
    assert aggregated[5]["candidate_recall"] == pytest.approx(0.5)


def test_final_test_evaluation_outputs_protocols_ablations_and_reuse(
    tmp_path: Path,
) -> None:
    processed_root, run_id = _make_full_run(tmp_path)
    run_rank_training(
        processed_root,
        run_id,
        "80-10-10",
        seed=42,
        embedding_dim=4,
        layers=1,
        batch_size=2,
        max_epochs=1,
        min_epochs=1,
        patience=1,
        device="cpu",
    )
    run_model_comparison(processed_root, run_id, "80-10-10", seed=42)
    inv_dir = run_inventory_evaluation(processed_root, run_id, "80-10-10", seed=42)

    output = run_final_test_evaluation(processed_root, run_id, "80-10-10", seed=42)
    assert output == processed_root / run_id / "split_80-10-10" / "final_test" / "seed_42"

    expected_csvs = {
        "model_comparison.csv",
        "experiment_metrics.csv",
        "seed_metrics_wide.csv",
        "per_user_metrics.csv",
        "candidate_comparison.csv",
        "candidate_jaccard_per_user.csv",
        "test_retrieval_user_coverage.csv",
        "category_ablation_metrics.csv",
        "category_ablation_per_user.csv",
        "category_ablation_summary.csv",
        "ablation_metrics.csv",
        "timing_metrics.csv",
    }
    config = json.loads((output / "model_config.json").read_text(encoding="utf-8"))
    assert config["stage_version"] == FINAL_TEST_STAGE_VERSION
    assert config["evaluation_split"] == "test"
    assert config["selection_rule"]["test_used_for_selection"] is False
    assert config["selection_rule"]["test_executed_once_with_locked_selection"] is True
    assert config["evaluation_protocols"]["event_query_level"]["mixed_with_user_level"] is False
    assert set(config["artifacts"]) == expected_csvs
    for filename, digest in config["artifacts"].items():
        assert sha256_file(output / filename) == digest

    mc_df = pd.read_csv(output / "model_comparison.csv")
    exp_df = pd.read_csv(output / "experiment_metrics.csv")
    assert mc_df.equals(exp_df)
    assert mc_df.columns.tolist() == list(TIDY_METRIC_COLUMNS)
    assert len(mc_df) == len(PROTOCOLS) * len(MODEL_NAMES) * 2 * len(K_VALUES)
    assert set(mc_df["evaluation_split"]) == {"test"}
    assert set(mc_df["comparison_protocol"]) == set(PROTOCOLS)
    assert set(mc_df["model"]) == set(MODEL_NAMES)
    assert set(mc_df["scope"]) == {"all_users", "warm_users"}
    assert (~mc_df["inventory_enabled"]).all()

    wide_df = pd.read_csv(output / "seed_metrics_wide.csv")
    assert len(wide_df) == len(PROTOCOLS) * len(MODEL_NAMES) * 2
    row_tidy = mc_df.loc[
        (mc_df["comparison_protocol"] == "shared_candidate")
        & (mc_df["model"] == "Hybrid")
        & (mc_df["scope"] == "all_users")
        & (mc_df["k"] == 50)
    ].iloc[0]
    row_wide = wide_df.loc[
        (wide_df["comparison_protocol"] == "shared_candidate")
        & (wide_df["model"] == "Hybrid")
        & (wide_df["scope"] == "all_users")
    ].iloc[0]
    assert row_wide["ndcg_at_50"] == pytest.approx(row_tidy["ndcg"])
    assert row_wide["recall_at_50"] == pytest.approx(row_tidy["recall"])

    per_user_df = pd.read_csv(output / "per_user_metrics.csv")
    cold_row = per_user_df.loc[
        (per_user_df["user_id"] == 4)
        & (per_user_df["comparison_protocol"] == "all_catalog")
        & (per_user_df["model"] == "ALS")
        & (per_user_df["scope"] == "all_users")
    ].iloc[0]
    assert bool(cold_row["is_warm"]) is False
    assert cold_row["candidate_count"] == 0
    assert cold_row["ndcg"] == 0.0
    assert cold_row["candidate_recall"] == 0.0
    assert (per_user_df.loc[per_user_df["scope"] == "warm_users", "user_id"] == 4).sum() == 0

    cand_comp = pd.read_csv(output / "candidate_comparison.csv")
    assert set(cand_comp["k_als"]) == {100, 250, 500, 1000}
    assert set(cand_comp["evaluation_split"]) == {"test"}
    cov_df = pd.read_csv(output / "test_retrieval_user_coverage.csv")
    assert cov_df["user_id"].tolist() == [1, 2, 4]

    cat_per_user = pd.read_csv(output / "category_ablation_per_user.csv")
    assert set(cat_per_user["comparison_protocol"]) == set(PROTOCOLS)
    assert np.allclose(
        cat_per_user["ndcg_at_50_delta"].to_numpy(),
        cat_per_user["ndcg_at_50_ui_item_category"].to_numpy()
        - cat_per_user["ndcg_at_50_ui_only"].to_numpy(),
    )
    cat_summary = pd.read_csv(output / "category_ablation_summary.csv")
    assert np.allclose(
        cat_summary["category_delta_mean"].to_numpy(),
        cat_summary["category_on_mean"].to_numpy()
        - cat_summary["category_off_mean"].to_numpy(),
    )

    ablation_df = pd.read_csv(output / "ablation_metrics.csv")
    assert set(ablation_df["ablation"]) == {
        "category_off",
        "category_on",
        "lightgcn_only",
        "als_bpr_selected",
        "hybrid_equal_weight",
        "hybrid_selected",
        "candidate_source_als_only",
        "candidate_source_bpr_only",
        "candidate_source_union",
    }

    timing_df = pd.read_csv(output / "timing_metrics.csv")
    assert timing_df.columns.tolist() == list(TIMING_COLUMNS)
    assert {"train_als", "train_bpr", "retrieve", "train_gnn", "rank", "inventory", "evaluate"}.issubset(
        set(timing_df["stage"])
    )

    # Reuse check
    assert run_final_test_evaluation(processed_root, run_id, "80-10-10", seed=42) == output

    # Preprocess allowed_additional_roots compatibility check
    assert _verify_reusable_artifact_directory(
        processed_root / run_id,
        config_filename="manifest.json",
        stage="Preprocess",
        expected_fields={"dataset": "retailrocket", "run_id": run_id},
        allowed_additional_roots=(
            Path("split_80-10-10/retrieve"),
            Path("split_80-10-10/rank"),
            Path("split_80-10-10/model_comparison"),
            Path("split_80-10-10/inventory"),
            Path("split_80-10-10/final_test"),
        ),
    )

    # Output tampering check
    (output / "model_comparison.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        run_final_test_evaluation(processed_root, run_id, "80-10-10", seed=42)

    # Upstream tampering check
    (inv_dir / "inventory_query_metrics.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash differs"):
        run_final_test_evaluation(processed_root, run_id, "80-10-10", seed=42)


def test_evaluation_module_contains_no_isolation_forest_references() -> None:
    source = (Path(__file__).resolve().parent / "evaluation.py").read_text(
        encoding="utf-8"
    )
    assert "IsolationForest" not in source
    assert "use_if" not in source
