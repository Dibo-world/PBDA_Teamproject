"""Contract tests for event-time as-of inventory evaluation."""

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

from Model.revision_pipeline.inventory import (
    INVENTORY_STAGE_VERSION,
    K_VALUES,
    QUERY_METRIC_COLUMNS,
    RECOMMENDATION_COLUMNS,
    SNAPSHOT_COLUMNS,
    TEST_FIXED_GAMMA,
    VALIDATION_GAMMAS,
    apply_inventory_adjustment,
    run_inventory_evaluation,
)
from Model.revision_pipeline.model_comparison import run_model_comparison
from Model.revision_pipeline.preprocessing import (
    PREPROCESS_STAGE_VERSION,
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


def _make_inventory_run(root: Path) -> tuple[Path, str]:
    run_id = "retailrocket_inventory_test"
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
    # Test queries:
    # - user 1 at ts=200 has two positive events collapsed into one query truth {10, 11}
    # - user 1 at ts=300 has positive event {13} (same user, later timestamp -> different as-of inventory)
    # - user 2 at ts=250 has positive event {12}
    # - user 4 at ts=260 is a cold test user (0 candidates, included in all_users, excluded from warm_users)
    test = _interactions(
        [
            (200, 1, 10, "addtocart"),
            (200, 1, 11, "transaction"),
            (250, 2, 12, "transaction"),
            (260, 4, 10, "transaction"),
            (300, 1, 13, "addtocart"),
        ]
    )

    train.to_csv(split_dir / "train.csv", index=False)
    validation.to_csv(split_dir / "validation.csv", index=False)
    test.to_csv(split_dir / "test.csv", index=False)

    # Inventory history rules tested:
    # - item 10: duplicate ts=190 (part1 row 0 = unavailable, part2 row 1 = available) -> last wins (available=1)
    #            and future row at ts=250 (unavailable) must NOT leak to ts=200
    # - item 11: exact ts=200 unavailable (available=0), then ts=300 available
    # - item 12: unparseable/unknown row at ts=150 -> availability_status="unknown", available=NA, property_timestamp=NA
    # - item 13: no inventory rows at all -> availability_status="unknown", available=NA, property_timestamp=NA
    inventory_history = pd.DataFrame(
        [
            (190, 10, 0, "unavailable", "0", "item_properties_part1.csv", 0),
            (190, 10, 1, "available", "1", "item_properties_part2.csv", 1),
            (250, 10, 0, "unavailable", "0", "item_properties_part1.csv", 2),
            (200, 11, 0, "unavailable", "0", "item_properties_part1.csv", 3),
            (300, 11, 1, "available", "1", "item_properties_part1.csv", 4),
            (150, 12, pd.NA, "unknown", "bad_val", "item_properties_part1.csv", 5),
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
    )
    inventory_path = run_dir / "inventory_history.csv"
    inventory_history.to_csv(inventory_path, index=False)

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

    # Set up ALS/BPR embeddings so that for user 1:
    # item 11 has slightly higher base score than item 10, so off ranks 11 > 10,
    # while with gamma=1.5 item 10 (available) overtakes item 11 (unavailable)!
    als_users = [[1.0, 0.0], [0.0, 1.0]]
    bpr_users = [[1.0, 0.0], [0.0, 1.0]]
    als_items = [[0.85, 0.1], [1.0, 0.1], [0.2, 0.9], [0.3, 0.8]]
    bpr_items = [[0.85, 0.1], [1.0, 0.1], [0.2, 0.9], [0.3, 0.8]]
    item_ids = [10, 11, 12, 13]
    embedding_specs = (
        ("als_user_embeddings.csv", "user_id", [1, 2], als_users),
        ("als_item_embeddings.csv", "item_id", item_ids, als_items),
        ("bpr_user_embeddings.csv", "user_id", [1, 2], bpr_users),
        ("bpr_item_embeddings.csv", "item_id", item_ids, bpr_items),
    )
    for filename, entity_column, ids, values in embedding_specs:
        _write_embeddings(retrieve_dir / filename, entity_column, ids, values)

    als_vectors = {user_id: np.asarray(vector) for user_id, vector in zip([1, 2], als_users)}
    bpr_vectors = {user_id: np.asarray(vector) for user_id, vector in zip([1, 2], bpr_users)}
    als_item_vectors = {
        item_id: np.asarray(vector) for item_id, vector in zip(item_ids, als_items)
    }
    bpr_item_vectors = {
        item_id: np.asarray(vector) for item_id, vector in zip(item_ids, bpr_items)
    }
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


def test_apply_inventory_adjustment_leaves_unknown_and_unavailable_unchanged() -> None:
    base = np.asarray([1.0, 0.8, 0.6], dtype=np.float64)
    statuses = np.asarray(["available", "unavailable", "unknown"], dtype=object)

    off = apply_inventory_adjustment(
        base, statuses, inventory_enabled=False, gamma=1.5
    )
    on = apply_inventory_adjustment(
        base, statuses, inventory_enabled=True, gamma=1.5
    )
    assert np.allclose(off, base)
    assert np.allclose(on, [1.5, 0.8, 0.6])


def test_inventory_evaluation_enforces_asof_join_paired_metrics_and_reuse(
    tmp_path: Path,
) -> None:
    processed_root, run_id = _make_inventory_run(tmp_path)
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
    mc_dir = run_model_comparison(processed_root, run_id, "80-10-10", seed=42)
    # Verify model_comparison reuse stays intact across code additions
    assert run_model_comparison(processed_root, run_id, "80-10-10", seed=42) == mc_dir

    output = run_inventory_evaluation(processed_root, run_id, "80-10-10", seed=42)
    assert output == processed_root / run_id / "split_80-10-10" / "inventory" / "seed_42"

    config = json.loads((output / "model_config.json").read_text(encoding="utf-8"))
    assert config["stage_version"] == INVENTORY_STAGE_VERSION
    assert config["test_gamma"] == pytest.approx(TEST_FIXED_GAMMA)
    assert config["validation_sensitivity_gammas"] == list(VALIDATION_GAMMAS)
    assert config["selection_rule"]["test_used_for_selection"] is False
    assert config["query_summary"] == {
        "validation_all_queries": 3,
        "validation_warm_queries": 2,
        "test_all_queries": 4,
        "test_warm_queries": 3,
    }
    for filename, digest in config["artifacts"].items():
        assert sha256_file(output / filename) == digest

    # 1. Snapshot schema, no future leakage, stable duplicate tie-break, unknown nulls
    snapshot = pd.read_csv(output / "inventory_test_snapshot.csv")
    assert snapshot.columns.tolist() == list(SNAPSHOT_COLUMNS)
    assert (snapshot["user_id"] == 4).sum() == 0

    matched = snapshot.loc[snapshot["property_timestamp"].notna()]
    assert (matched["property_timestamp"] <= matched["test_timestamp"]).all()

    u1_t200_i10 = snapshot.loc[
        (snapshot["query_id"] == "1_200") & (snapshot["item_id"] == 10)
    ].iloc[0]
    assert u1_t200_i10["availability_status"] == "available"
    assert u1_t200_i10["available"] == 1
    assert u1_t200_i10["property_timestamp"] == 190

    u1_t300_i10 = snapshot.loc[
        (snapshot["query_id"] == "1_300") & (snapshot["item_id"] == 10)
    ].iloc[0]
    assert u1_t300_i10["availability_status"] == "unavailable"
    assert u1_t300_i10["available"] == 0
    assert u1_t300_i10["property_timestamp"] == 250

    u1_t200_i11 = snapshot.loc[
        (snapshot["query_id"] == "1_200") & (snapshot["item_id"] == 11)
    ].iloc[0]
    assert u1_t200_i11["availability_status"] == "unavailable"
    assert u1_t200_i11["property_timestamp"] == 200

    u1_t300_i11 = snapshot.loc[
        (snapshot["query_id"] == "1_300") & (snapshot["item_id"] == 11)
    ].iloc[0]
    assert u1_t300_i11["availability_status"] == "available"
    assert u1_t300_i11["property_timestamp"] == 300

    for unknown_item in (12, 13):
        unk_row = snapshot.loc[
            (snapshot["query_id"] == "1_200") & (snapshot["item_id"] == unknown_item)
        ].iloc[0]
        assert unk_row["availability_status"] == "unknown"
        assert pd.isna(unk_row["available"])
        assert pd.isna(unk_row["property_timestamp"])

    # 2. Test query metrics: 2 conditions * 2 scopes * 21 cutoffs = 84 rows
    test_metrics = pd.read_csv(output / "inventory_query_metrics.csv")
    assert test_metrics.columns.tolist() == list(QUERY_METRIC_COLUMNS)
    assert len(test_metrics) == 2 * 2 * len(K_VALUES)
    assert set(test_metrics["inventory_enabled"]) == {False, True}
    assert set(test_metrics["scope"]) == {"all_users", "warm_users"}

    all_k50_off = test_metrics.loc[
        (~test_metrics["inventory_enabled"])
        & (test_metrics["scope"] == "all_users")
        & (test_metrics["k"] == 50)
    ].iloc[0]
    warm_k50_off = test_metrics.loc[
        (~test_metrics["inventory_enabled"])
        & (test_metrics["scope"] == "warm_users")
        & (test_metrics["k"] == 50)
    ].iloc[0]
    assert all_k50_off["query_count"] == 4
    assert all_k50_off["user_count"] == 3
    assert warm_k50_off["query_count"] == 3
    assert warm_k50_off["user_count"] == 2
    assert all_k50_off["ndcg"] == pytest.approx(warm_k50_off["ndcg"] * (3 / 4))

    # 3. Validation sensitivity metrics: 5 conditions (off + 4 gammas) * 2 scopes * 21 cutoffs
    val_metrics = pd.read_csv(
        output / "inventory_validation_sensitivity_metrics.csv"
    )
    assert len(val_metrics) == 5 * 2 * len(K_VALUES)
    val_off = val_metrics.loc[
        (~val_metrics["inventory_enabled"]) & (val_metrics["scope"] == "all_users")
    ].sort_values("k")
    val_g1 = val_metrics.loc[
        (val_metrics["inventory_enabled"])
        & (val_metrics["gamma"] == 1.0)
        & (val_metrics["scope"] == "all_users")
    ].sort_values("k")
    assert np.allclose(val_off["ndcg"].to_numpy(), val_g1["ndcg"].to_numpy())
    assert np.allclose(val_off["recall"].to_numpy(), val_g1["recall"].to_numpy())

    # 4. Recommendations ordering, gamma scaling, and fixed base scores across user 1's timestamps
    recs = pd.read_csv(output / "inventory_query_recommendations.csv")
    assert recs.columns.tolist() == list(RECOMMENDATION_COLUMNS)
    q_200_off = recs.loc[
        (recs["query_id"] == "1_200") & (~recs["inventory_enabled"])
    ].sort_values("item_id")
    q_300_off = recs.loc[
        (recs["query_id"] == "1_300") & (~recs["inventory_enabled"])
    ].sort_values("item_id")
    assert np.allclose(
        q_200_off["base_score"].to_numpy(), q_300_off["base_score"].to_numpy()
    )

    q_200_on = recs.loc[
        (recs["query_id"] == "1_200") & (recs["inventory_enabled"])
    ].sort_values("rank")
    assert q_200_on["rank"].tolist() == [1, 2, 3, 4]
    avail_rows = q_200_on["availability_status"] == "available"
    assert np.allclose(
        q_200_on.loc[avail_rows, "inventory_score"].to_numpy(),
        q_200_on.loc[avail_rows, "base_score"].to_numpy() * TEST_FIXED_GAMMA,
    )
    assert np.allclose(
        q_200_on.loc[~avail_rows, "inventory_score"].to_numpy(),
        q_200_on.loc[~avail_rows, "base_score"].to_numpy(),
    )

    # 5. Per-query paired metrics & paired summary
    per_query = pd.read_csv(output / "inventory_query_per_query_metrics.csv")
    cold_q = per_query.loc[
        (per_query["user_id"] == 4)
        & (per_query["scope"] == "all_users")
        & (per_query["k"] == 50)
    ].iloc[0]
    assert bool(cold_q["is_warm"]) is False
    assert cold_q["candidate_count"] == 0
    assert cold_q["ndcg_off"] == 0.0
    assert cold_q["ndcg_on"] == 0.0
    assert cold_q["ndcg_delta"] == 0.0

    paired_summary = pd.read_csv(output / "paired_inventory_metrics.csv")
    row_50 = paired_summary.loc[
        (paired_summary["scope"] == "all_users")
        & (paired_summary["k"] == 50)
        & (paired_summary["metric"] == "ndcg")
    ].iloc[0]
    assert row_50["paired_query_count"] == 4
    assert row_50["delta_mean"] == pytest.approx(row_50["on_mean"] - row_50["off_mean"])

    # 6. Reuse & tampering detection
    assert run_inventory_evaluation(processed_root, run_id, "80-10-10", seed=42) == output
    (output / "inventory_query_metrics.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        run_inventory_evaluation(processed_root, run_id, "80-10-10", seed=42)


def test_inventory_module_contains_no_isolation_forest_references() -> None:
    inventory_source = (
        Path(__file__).resolve().parent / "inventory.py"
    ).read_text(encoding="utf-8")
    assert "IsolationForest" not in inventory_source
    assert "use_if" not in inventory_source
