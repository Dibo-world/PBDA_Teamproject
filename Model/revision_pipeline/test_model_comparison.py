"""Contract tests for validation-only model comparison."""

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

from Model.revision_pipeline.model_comparison import run_model_comparison
from Model.revision_pipeline.preprocessing import (
    PREPROCESS_STAGE_VERSION,
    sha256_file,
)
from Model.revision_pipeline.rank import run_rank_training
from Model.revision_pipeline.retrieve import RETRIEVE_STAGE_VERSION


def _interactions(rows: list[tuple[int, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": index,
                "timestamp": index + 1,
                "user_id": user_id,
                "item_id": item_id,
                "event_type": event_type,
            }
            for index, (user_id, item_id, event_type) in enumerate(rows)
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


def _make_model_run(root: Path) -> tuple[Path, str]:
    run_id = "retailrocket_model_comparison_test"
    run_dir = root / run_id
    split_dir = run_dir / "split_80-10-10"
    retrieve_dir = split_dir / "retrieve" / "seed_42"
    retrieve_dir.mkdir(parents=True)

    train = _interactions(
        [
            (1, 10, "view"),
            (1, 11, "addtocart"),
            (2, 11, "view"),
            (2, 12, "transaction"),
        ]
    )
    validation = _interactions(
        [
            (1, 12, "addtocart"),
            (2, 10, "transaction"),
            (3, 10, "transaction"),
        ]
    )
    train.to_csv(split_dir / "train.csv", index=False)
    validation.to_csv(split_dir / "validation.csv", index=False)

    category_path = run_dir / "category_history.csv"
    pd.DataFrame(
        [
            (1, 10, 7, "7", "properties.csv", 0),
            (2, 11, 8, "8", "properties.csv", 1),
            (3, 12, 9, "9", "properties.csv", 2),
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
                "artifacts": {"category_history.csv": sha256_file(category_path)},
            }
        ),
        encoding="utf-8",
    )

    als_users = [[1.0, 0.0], [0.0, 1.0]]
    bpr_users = [[0.0, 1.0], [1.0, 0.0]]
    als_items = [[0.1, 1.0], [1.0, 0.2], [0.8, 0.2]]
    bpr_items = [[0.1, 1.0], [0.4, 0.1], [0.8, 0.2]]
    embedding_specs = (
        ("als_user_embeddings.csv", "user_id", [1, 2], als_users),
        ("als_item_embeddings.csv", "item_id", [10, 11, 12], als_items),
        ("bpr_user_embeddings.csv", "user_id", [1, 2], bpr_users),
        ("bpr_item_embeddings.csv", "item_id", [10, 11, 12], bpr_items),
    )
    for filename, entity_column, ids, values in embedding_specs:
        _write_embeddings(retrieve_dir / filename, entity_column, ids, values)

    als_vectors = {user_id: np.asarray(vector) for user_id, vector in zip([1, 2], als_users)}
    bpr_vectors = {user_id: np.asarray(vector) for user_id, vector in zip([1, 2], bpr_users)}
    als_item_vectors = {
        item_id: np.asarray(vector) for item_id, vector in zip([10, 11, 12], als_items)
    }
    bpr_item_vectors = {
        item_id: np.asarray(vector) for item_id, vector in zip([10, 11, 12], bpr_items)
    }
    candidates = pd.DataFrame(
        [
            (
                user_id,
                item_id,
                float(als_vectors[user_id] @ als_item_vectors[item_id]),
                float(bpr_vectors[user_id] @ bpr_item_vectors[item_id]),
            )
            for user_id, item_id in ((1, 12), (2, 10))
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


def test_model_comparison_writes_both_protocols_and_reuses_verified_outputs(
    tmp_path: Path,
) -> None:
    processed_root, run_id = _make_model_run(tmp_path)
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

    output = run_model_comparison(processed_root, run_id, "80-10-10", seed=42)
    results = pd.read_csv(output / "model_comparison.csv")
    assert len(results) == 2 * 5 * 2 * 21
    assert set(results["comparison_protocol"]) == {
        "all_catalog",
        "shared_candidate",
    }
    assert set(results["model"]) == {"ALS", "BPR", "LightGCN", "ALS+BPR", "Hybrid"}
    assert set(results["scope"]) == {"all_users", "warm_users"}
    assert set(results["k"]) == {5, 10, 20, *range(30, 201, 10)}
    als_all_catalog = results.loc[
        (results["comparison_protocol"] == "all_catalog")
        & (results["model"] == "ALS")
        & (results["scope"] == "all_users")
        & (results["k"] == 50)
    ].iloc[0]
    hybrid_all_catalog = results.loc[
        (results["comparison_protocol"] == "all_catalog")
        & (results["model"] == "Hybrid")
        & (results["scope"] == "all_users")
        & (results["k"] == 50)
    ].iloc[0]
    assert als_all_catalog["recall"] == pytest.approx(2 / 3)
    assert als_all_catalog["candidate_recall"] == pytest.approx(2 / 3)
    assert als_all_catalog["mean_candidate_count"] == pytest.approx(2.0)
    assert hybrid_all_catalog["candidate_recall"] == pytest.approx(2 / 3)
    assert hybrid_all_catalog["mean_candidate_count"] == pytest.approx(2 / 3)

    per_user = pd.read_csv(output / "per_user_metrics.csv")
    cold_user = per_user.loc[
        (per_user["user_id"] == 3)
        & (per_user["comparison_protocol"] == "all_catalog")
        & (per_user["model"] == "ALS")
        & (per_user["scope"] == "all_users")
        & (per_user["k"] == 50)
    ].iloc[0]
    assert cold_user["ndcg"] == 0
    assert cold_user["candidate_recall"] == 0
    assert cold_user["candidate_count"] == 0

    config = json.loads((output / "model_config.json").read_text(encoding="utf-8"))
    assert config["selection"]["all_catalog"]["test_used_for_selection"] is False
    assert config["selection"]["shared_candidate"]["test_used_for_selection"] is False
    for protocol in ("all_catalog", "shared_candidate"):
        assert sum(config["selection"][protocol]["als_bpr"]["weights"].values()) == 1
        assert sum(config["selection"][protocol]["hybrid"]["weights"].values()) == 1
    for filename, digest in config["artifacts"].items():
        assert sha256_file(output / filename) == digest

    assert run_model_comparison(processed_root, run_id, "80-10-10", seed=42) == output
    (output / "model_comparison.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        run_model_comparison(processed_root, run_id, "80-10-10", seed=42)
