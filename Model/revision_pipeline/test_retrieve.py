"""Focused tests for ALS/BPR retrieval and validation candidate contracts."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Model.revision_pipeline.candidate_analysis import rank_factor_candidates
from Model.revision_pipeline.preprocessing import sha256_file
from Model.revision_pipeline.retrieve import (
    PopularityNegativeSampler,
    UniformNegativeSampler,
    _als_solve_factors,
    _resolve_device,
    run_retrieval,
)
from Model.revision_pipeline.progress import ProgressReporter


def _interactions(rows: list[tuple[int, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": index,
                "timestamp": 1_000_000 + index * 1_000,
                "user_id": user_id,
                "item_id": item_id,
                "event_type": event_type,
            }
            for index, (user_id, item_id, event_type) in enumerate(rows)
        ],
        columns=["event_id", "timestamp", "user_id", "item_id", "event_type"],
    )


def _make_processed_run(root: Path) -> tuple[Path, str]:
    run_id = "retailrocket_retrieve_test"
    run_dir = root / run_id
    split_dir = run_dir / "split_80-10-10"
    split_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps({"dataset": "retailrocket", "run_id": run_id}),
        encoding="utf-8",
    )
    train = _interactions(
        [
            (1, 10, "view"),
            (1, 11, "addtocart"),
            (1, 12, "view"),
            (2, 10, "view"),
            (2, 12, "transaction"),
            (2, 13, "view"),
            (3, 11, "view"),
            (3, 13, "addtocart"),
            (3, 14, "view"),
        ]
    )
    validation = _interactions(
        [
            (1, 13, "addtocart"),
            (2, 14, "transaction"),
            (3, 10, "addtocart"),
            (4, 12, "transaction"),
            (1, 14, "view"),
        ]
    )
    train.to_csv(split_dir / "train.csv", index=False)
    validation.to_csv(split_dir / "validation.csv", index=False)
    return root, run_id


def test_popularity_negative_sampler_excludes_history_and_marks_saturation() -> None:
    sampler = PopularityNegativeSampler(
        pairs=np.asarray([[0, 0], [0, 1], [1, 1]], dtype=np.int64),
        item_count=3,
        popularity=np.asarray([100.0, 3.0, 1.0]),
    )
    negatives = sampler.sample(
        np.asarray([0, 1, 1], dtype=np.int64), np.random.default_rng(42)
    )
    assert negatives[0] == 2
    assert all(item_id in {0, 2} for item_id in negatives[1:])

    saturated = PopularityNegativeSampler(
        pairs=np.asarray([[0, 0], [0, 1], [0, 2]], dtype=np.int64),
        item_count=3,
        popularity=np.ones(3),
    )
    assert saturated.sample(np.asarray([0]), np.random.default_rng(0)).tolist() == [-1]


def test_uniform_negative_sampler_excludes_history_and_is_uniform() -> None:
    sampler = UniformNegativeSampler(
        pairs=np.asarray([[0, 0]], dtype=np.int64),
        item_count=4,
    )
    negatives = sampler.sample(
        np.full(12_000, 0, dtype=np.int64), np.random.default_rng(42)
    )
    assert 0 not in negatives
    counts = np.bincount(negatives, minlength=4)
    assert counts[1:].max() - counts[1:].min() < 250


def test_als_factor_update_solves_implicit_confidence_normal_equations() -> None:
    confidence = csr_matrix(
        np.asarray([[3.0, 0.0, 1.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    )
    fixed = np.asarray([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    regularization = 0.25
    progress = ProgressReporter(total_steps=1, stream=StringIO())

    with progress.task("solve ALS factors"):
        actual = _als_solve_factors(
            confidence, fixed, regularization, progress, 0, 2
        )

    gram = fixed.T @ fixed
    expected = []
    for row in range(confidence.shape[0]):
        start, end = confidence.indptr[row : row + 2]
        indices = confidence.indices[start:end]
        values = confidence.data[start:end]
        observed = fixed[indices]
        normal = gram + (observed.T * (values - 1.0)) @ observed
        normal += np.eye(fixed.shape[1]) * regularization
        expected.append(np.linalg.solve(normal, observed.T @ values))

    np.testing.assert_allclose(actual, np.asarray(expected), rtol=1e-6, atol=1e-6)


def test_topk_breaks_score_ties_by_ascending_item_id() -> None:
    indices, scores = rank_factor_candidates(
        user_ids=np.asarray([7]),
        user_indices=np.asarray([0]),
        user_factors=np.zeros((1, 2), dtype=np.float32),
        item_ids=np.asarray([30, 10, 20], dtype=np.int64),
        item_factors=np.zeros((3, 2), dtype=np.float32),
        k=2,
    )
    assert indices.tolist() == [[1, 2]]
    assert scores.tolist() == [[0.0, 0.0]]


def test_cuda_request_fails_explicitly_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("Model.revision_pipeline.retrieve.torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no available CUDA device"):
        _resolve_device("cuda")


def test_retrieve_rejects_run_id_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="single safe directory name"):
        run_retrieval(tmp_path, "..\\outside", "80-10-10", device="cpu")


@pytest.mark.parametrize(
    ("negative_sampler", "expected_sampler"),
    (
        ("popularity", "popularity_excluding_train_history"),
        ("uniform", "uniform_excluding_train_history"),
    ),
)
def test_retrieve_writes_selected_models_and_validation_candidate_contract(
    tmp_path: Path,
    negative_sampler: str,
    expected_sampler: str,
) -> None:
    processed_root, run_id = _make_processed_run(tmp_path)
    output = run_retrieval(
        processed_root,
        run_id,
        "80-10-10",
        seed=7,
        device="cpu",
        factors=4,
        als_iterations=3,
        bpr_epochs=3,
        bpr_min_epochs=1,
        bpr_patience=2,
        bpr_batch_size=4,
        bpr_negative_sampler=negative_sampler,
    )

    config = json.loads((output / "model_config.json").read_text(encoding="utf-8"))
    assert config["model_parameters"]["als"]["checkpoint_iterations"] == [3]
    assert config["model_parameters"]["bpr"]["selected_epoch"] in {1, 2, 3}
    assert config["model_parameters"]["bpr"]["negative_sampling"] == expected_sampler
    assert config["environment"]["device"] == "cpu"
    assert config["selection"]["bpr_metric"].startswith(
        "validation all-user Candidate Recall@50"
    )
    assert config["selection"]["test_used_for_selection"] is False
    for relative_path, expected_hash in config["artifacts"].items():
        assert sha256_file(output / relative_path) == expected_hash

    for filename in (
        "als_user_embeddings.csv",
        "als_item_embeddings.csv",
        "bpr_user_embeddings.csv",
        "bpr_item_embeddings.csv",
        "als_candidates.csv",
        "bpr_candidates.csv",
        "als_bpr_candidates_union.csv",
        "candidate_jaccard_per_user.csv",
        "retrieval_user_coverage.csv",
        "retrieval_metrics.csv",
        "als_training_history.csv",
        "bpr_training_history.csv",
    ):
        assert (output / filename).is_file()

    coverage = pd.read_csv(output / "retrieval_user_coverage.csv")
    cold_user = coverage.loc[coverage["user_id"] == 4].iloc[0]
    assert not bool(cold_user["is_warm"])
    assert cold_user["union_candidate_count_at_500"] == 0
    assert cold_user["union_recall_at_500"] == 0.0

    union = pd.read_csv(output / "als_bpr_candidates_union.csv")
    assert not union.duplicated(["user_id", "item_id"]).any()
    assert (union["in_als_topk"] | union["in_bpr_topk"]).all()
    assert union["als_score"].notna().all()
    assert union["bpr_score"].notna().all()
    bpr_history = pd.read_csv(output / "bpr_training_history.csv")
    assert "validation_candidate_recall_at_50" in bpr_history.columns

    assert (
        run_retrieval(
            processed_root,
            run_id,
            "80-10-10",
            seed=7,
            device="cpu",
            factors=4,
            als_iterations=3,
            bpr_epochs=3,
            bpr_min_epochs=1,
            bpr_patience=2,
            bpr_batch_size=4,
            bpr_negative_sampler=negative_sampler,
        )
        == output
    )
    with pytest.raises(FileExistsError, match="does not match this run"):
        run_retrieval(
            processed_root,
            run_id,
            "80-10-10",
            seed=7,
            device="cpu",
            factors=5,
            als_iterations=3,
            bpr_epochs=3,
            bpr_min_epochs=1,
            bpr_patience=2,
            bpr_batch_size=4,
            bpr_negative_sampler=negative_sampler,
        )
