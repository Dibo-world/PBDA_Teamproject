"""Contract tests for train-only LightGCN rank training."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Model.revision_pipeline.preprocessing import sha256_file
from Model.revision_pipeline.category_ablation import run_category_ablation
from Model.revision_pipeline.rank import (
    _build_training_graph,
    _candidate_scores,
    _normalized_adjacency,
    _rank_candidates,
    run_rank_training,
)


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


def test_graph_keeps_unique_train_edges_and_only_asof_categories() -> None:
    train = _interactions(
        [
            (1, 10, "view"),
            (1, 10, "addtocart"),
            (1, 11, "view"),
            (2, 10, "transaction"),
        ]
    )
    categories = pd.DataFrame(
        [
            (1, 10, 4, "4", "part1.csv", 0),
            (4, 10, 5, "5", "part1.csv", 1),
            (5, 10, 99, "99", "part2.csv", 0),
            (2, 11, 6, "6", "part1.csv", 2),
        ],
        columns=[
            "timestamp",
            "item_id",
            "category_id",
            "raw_value",
            "source_file",
            "source_row_index",
        ],
    )

    graph = _build_training_graph(
        train, categories, "graph_ui_item_category"
    )

    assert len(graph.user_item_pairs) == 3
    assert len(graph.item_category_pairs) == 2
    assert graph.category_ids.tolist() == [5, 6]
    assert graph.category_link_coverage == pytest.approx(1.0)
    assert graph.train_cutoff == 4
    assert graph.edges["edge_type"].value_counts().to_dict() == {
        "user_item": 3,
        "item_category": 2,
    }


def test_edge_dropout_removes_both_directions_but_keeps_category_edges() -> None:
    train = _interactions([(1, 10, "view"), (2, 11, "addtocart")])
    categories = pd.DataFrame(
        [(1, 10, 7, "7", "part1.csv", 0)],
        columns=[
            "timestamp",
            "item_id",
            "category_id",
            "raw_value",
            "source_file",
            "source_row_index",
        ],
    )
    graph = _build_training_graph(
        train, categories, "graph_ui_item_category"
    )

    adjacency = _normalized_adjacency(
        graph,
        training=True,
        edge_dropout=1.0,
        rng=np.random.default_rng(42),
        device=torch.device("cpu"),
    ).to_dense()

    assert torch.count_nonzero(adjacency[: len(graph.user_ids)]).item() == 0
    assert torch.count_nonzero(adjacency).item() == 2
    assert torch.equal(adjacency, adjacency.T)


def _make_rank_run(root: Path) -> tuple[Path, str]:
    run_id = "retailrocket_rank_test"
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
            (3, 10, "view"),
            (3, 12, "addtocart"),
        ]
    )
    validation = _interactions(
        [
            (1, 12, "addtocart"),
            (2, 10, "transaction"),
            (3, 11, "addtocart"),
            (4, 10, "transaction"),
        ]
    )
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    train.to_csv(train_path, index=False)
    validation.to_csv(validation_path, index=False)

    category_path = run_dir / "category_history.csv"
    pd.DataFrame(
        [
            (1, 10, 7, "7", "part1.csv", 0),
            (2, 12, 8, "8", "part1.csv", 1),
            (7, 11, 99, "99", "part2.csv", 0),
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

    candidate_path = retrieve_dir / "als_bpr_candidates_union.csv"
    candidates = pd.DataFrame(
        [
            (1, 10, 0.8, 0.6),
            (1, 11, 0.4, 0.7),
            (1, 12, 0.2, 0.5),
            (2, 10, 0.6, 0.8),
            (2, 11, 0.5, 0.4),
            (2, 12, 0.3, 0.2),
            (3, 10, 0.9, 0.5),
            (3, 11, 0.3, 0.6),
            (3, 12, 0.2, 0.4),
        ],
        columns=["user_id", "item_id", "als_score", "bpr_score"],
    )
    candidates.to_csv(candidate_path, index=False)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "artifacts": {
                    "category_history.csv": sha256_file(category_path)
                },
            }
        ),
        encoding="utf-8",
    )
    (retrieve_dir / "model_config.json").write_text(
        json.dumps(
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": "80-10-10",
                "seed": 42,
                "training_inputs": {
                    "sha256": {
                        "train.csv": sha256_file(train_path),
                        "validation.csv": sha256_file(validation_path),
                        "preprocessing_manifest.json": sha256_file(
                            run_dir / "manifest.json"
                        ),
                    }
                },
                "artifacts": {
                    "als_bpr_candidates_union.csv": sha256_file(candidate_path)
                },
            }
        ),
        encoding="utf-8",
    )
    return root, run_id


def test_rank_training_writes_all_loss_graph_variants_and_validates_hashes(
    tmp_path: Path,
) -> None:
    processed_root, run_id = _make_rank_run(tmp_path)

    outputs = run_rank_training(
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

    assert len(outputs) == 4
    for output in outputs:
        config = json.loads(
            (output / "model_config.json").read_text(encoding="utf-8")
        )
        assert config["selection"]["test_used_for_selection"] is False
        assert config["model_parameters"]["selected_epoch"] == 1
        for filename, expected_hash in config["artifacts"].items():
            assert sha256_file(output / filename) == expected_hash
        scores = pd.read_csv(output / "candidate_scores.csv")
        ranked = pd.read_csv(output / "ranked_candidates.csv")
        assert scores.columns.tolist() == [
            "user_id",
            "item_id",
            "als_score",
            "bpr_score",
            "gnn_score",
            "als_norm",
            "bpr_norm",
            "gnn_norm",
        ]
        assert not ranked.duplicated(["user_id", "item_id"]).any()

    ui_only_edges = pd.read_csv(outputs[0] / "edges.csv")
    category_edges = pd.read_csv(outputs[1] / "edges.csv")
    assert set(ui_only_edges["edge_type"]) == {"user_item"}
    assert set(category_edges["edge_type"]) == {"user_item", "item_category"}

    ablation_dir = run_category_ablation(
        processed_root, run_id, "80-10-10", seed=42
    )
    ablation_config = json.loads(
        (ablation_dir / "model_config.json").read_text(encoding="utf-8")
    )
    assert ablation_config["evaluation_split"] == "validation"
    assert ablation_config["comparison_protocol"] == "shared_candidate"
    assert ablation_config["category_graph"]["link_coverage_by_loss"] == {
        "loss_infonce": pytest.approx(2 / 3),
        "loss_bpr": pytest.approx(2 / 3),
    }
    for filename, expected_hash in ablation_config["artifacts"].items():
        assert sha256_file(ablation_dir / filename) == expected_hash
    per_user = pd.read_csv(ablation_dir / "category_ablation_per_user.csv")
    assert set(per_user["scope"]) == {"all_users", "warm_users"}
    assert set(per_user["loss"]) == {"loss_infonce", "loss_bpr"}
    assert per_user["candidate_count"].max() > 0
    cold_user = per_user.loc[per_user["user_id"] == 4]
    assert not cold_user.empty
    assert (cold_user["candidate_count"] == 0).all()
    assert (cold_user["ndcg_at_50_ui_only"] == 0).all()
    summary = pd.read_csv(ablation_dir / "category_ablation_summary.csv")
    assert set(summary["metric"]) == {"ndcg", "recall"}
    assert set(summary["k"]) == {5, 10, 20, *range(30, 201, 10)}
    assert summary["paired_user_count"].gt(0).all()
    assert run_category_ablation(
        processed_root, run_id, "80-10-10", seed=42
    ) == ablation_dir

    assert run_rank_training(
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
    ) == outputs

    with pytest.raises(FileExistsError, match="does not match this run"):
        run_rank_training(
            processed_root,
            run_id,
            "80-10-10",
            seed=42,
            embedding_dim=4,
            layers=2,
            batch_size=2,
            max_epochs=1,
            min_epochs=1,
            patience=1,
            device="cpu",
        )

    (outputs[0] / "candidate_scores.csv").write_text("corrupted\n", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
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
