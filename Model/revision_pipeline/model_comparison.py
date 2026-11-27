"""Compare retrieval and ranking models on validation-only candidate protocols."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from .preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from .rank import GRAPH_VARIANTS, LOSS_CONFIGS, RANK_STAGE_VERSION
    from .retrieve import RETRIEVE_STAGE_VERSION
else:
    from preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from rank import GRAPH_VARIANTS, LOSS_CONFIGS, RANK_STAGE_VERSION
    from retrieve import RETRIEVE_STAGE_VERSION


MODEL_COMPARISON_STAGE_VERSION = 1
K_VALUES = (5, 10, 20, *range(30, 201, 10))
PROTOCOLS = ("all_catalog", "shared_candidate")
MODEL_NAMES = ("ALS", "BPR", "LightGCN", "ALS+BPR", "Hybrid")
RETRIEVE_EMBEDDINGS = {
    "ALS": ("als_user_embeddings.csv", "als_item_embeddings.csv"),
    "BPR": ("bpr_user_embeddings.csv", "bpr_item_embeddings.csv"),
}
RANK_REQUIRED_ARTIFACTS = (
    "user_embeddings.csv",
    "item_embeddings.csv",
    "candidate_scores.csv",
)
METRIC_COLUMNS = (
    "ndcg",
    "recall",
    "precision",
    "hit_ratio",
    "mrr",
    "map",
    "coverage",
    "candidate_recall",
)
TWO_MODEL_WEIGHTS = tuple((index / 10.0, 1.0 - index / 10.0) for index in range(11))
THREE_MODEL_WEIGHTS = tuple(
    (als / 10.0, bpr / 10.0, (10 - als - bpr) / 10.0)
    for als in range(11)
    for bpr in range(11 - als)
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"unreadable model configuration: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"model configuration must be a JSON object: {path}")
    return value


def _verify_declared_artifact(
    directory: Path, config: dict[str, Any], filename: str
) -> Path:
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"required upstream artifact not found: {path}")
    artifacts = config.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"model_config.json is missing artifact hashes: {directory}")
    expected_hash = artifacts.get(filename)
    if not expected_hash or sha256_file(path) != expected_hash:
        raise ValueError(f"{filename} hash differs from model_config.json: {path}")
    return path


def _load_embeddings(
    path: Path, entity_column: str, factor_prefix: str
) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    factor_columns = sorted(
        (column for column in frame.columns if column.startswith(factor_prefix)),
        key=lambda column: int(column.removeprefix(factor_prefix)),
    )
    if entity_column not in frame or not factor_columns:
        raise ValueError(f"{path.name} is missing entity or embedding columns")
    numeric_ids = pd.to_numeric(frame[entity_column], errors="coerce")
    if (
        frame.empty
        or numeric_ids.isna().any()
        or not np.isfinite(numeric_ids.to_numpy(dtype=np.float64)).all()
        or not np.equal(
            numeric_ids.to_numpy(dtype=np.float64),
            np.floor(numeric_ids.to_numpy(dtype=np.float64)),
        ).all()
        or numeric_ids.min() < np.iinfo(np.int64).min
        or numeric_ids.max() > np.iinfo(np.int64).max
        or numeric_ids.duplicated().any()
    ):
        raise ValueError(f"{path.name} has invalid or duplicate entity IDs")
    ids = numeric_ids.to_numpy(dtype=np.int64)
    values = frame[factor_columns].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name} contains non-finite embeddings")
    order = np.argsort(ids, kind="stable")
    return ids[order], values[order]


def _validate_pair_frame(frame: pd.DataFrame, source: str) -> None:
    required = {"user_id", "item_id"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{source} is missing user_id/item_id columns")
    for column in ("user_id", "item_id"):
        numeric_ids = pd.to_numeric(frame[column], errors="coerce")
        values = numeric_ids.to_numpy(dtype=np.float64)
        if (
            numeric_ids.isna().any()
            or not np.isfinite(values).all()
            or not np.equal(values, np.floor(values)).all()
        ):
            raise ValueError(f"{source} has invalid {column} values")
    if frame.duplicated(["user_id", "item_id"]).any():
        raise ValueError(f"{source} contains duplicate user-item pairs")


def _validate_retrieve_scores(
    candidates: pd.DataFrame,
    model_embeddings: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
) -> None:
    users = candidates["user_id"].to_numpy(dtype=np.int64)
    items = candidates["item_id"].to_numpy(dtype=np.int64)
    for model_name, score_column in (("ALS", "als_score"), ("BPR", "bpr_score")):
        user_ids, user_values = model_embeddings[model_name]["users"]
        item_ids, item_values = model_embeddings[model_name]["items"]
        user_indices = np.searchsorted(user_ids, users)
        item_indices = np.searchsorted(item_ids, items)
        if (
            (user_indices >= len(user_ids)).any()
            or (item_indices >= len(item_ids)).any()
            or not np.array_equal(user_ids[user_indices], users)
            or not np.array_equal(item_ids[item_indices], items)
        ):
            raise ValueError(f"Retrieve union contains unknown {model_name} entities")
        expected = np.einsum(
            "ij,ij->i", user_values[user_indices], item_values[item_indices]
        )
        actual = candidates[score_column].to_numpy(dtype=np.float64)
        if not np.allclose(actual, expected, rtol=1e-5, atol=1e-5):
            raise ValueError(
                f"Retrieve {score_column} differs from its stored embeddings"
            )


def _validation_truth(validation: pd.DataFrame) -> dict[int, set[int]]:
    positives = validation.loc[
        validation["event_type"].isin(("addtocart", "transaction"))
    ]
    return {
        int(user_id): set(group["item_id"].astype(int))
        for user_id, group in positives.groupby("user_id", sort=True)
    }


def _normalized(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64, copy=False)
    if not len(values):
        return values
    span = float(values.max() - values.min())
    if span <= 0.0:
        return np.zeros(len(values), dtype=np.float64)
    return (values - float(values.min())) / span


def _rank_items(
    item_ids: np.ndarray, scores: np.ndarray, limit: int = max(K_VALUES)
) -> np.ndarray:
    if len(item_ids) != len(scores):
        raise ValueError("item IDs and scores must have equal length")
    if not np.isfinite(scores).all():
        raise ValueError("ranking scores contain non-finite values")
    order = np.lexsort((item_ids, -scores))
    return item_ids[order[: min(limit, len(order))]]


def _user_metrics(
    recommendations: np.ndarray,
    relevant: set[int],
    cutoffs: tuple[int, ...] = K_VALUES,
) -> dict[int, dict[str, float]]:
    results: dict[int, dict[str, float]] = {}
    if not relevant:
        raise ValueError("validation truth must contain at least one relevant item")
    for cutoff in cutoffs:
        top = recommendations[:cutoff]
        hits = np.fromiter(
            (int(item_id) in relevant for item_id in top),
            dtype=np.int8,
            count=len(top),
        )
        hit_count = int(hits.sum())
        discounts = 1.0 / np.log2(np.arange(2, len(top) + 2, dtype=np.float64))
        dcg = float(np.dot(hits, discounts))
        ideal_count = min(len(relevant), cutoff)
        ideal_dcg = float(
            np.sum(1.0 / np.log2(np.arange(2, ideal_count + 2, dtype=np.float64)))
        )
        hit_positions = np.flatnonzero(hits)
        ap = 0.0
        if len(hit_positions):
            precision_at_hits = np.arange(1, len(hit_positions) + 1) / (
                hit_positions + 1
            )
            ap = float(precision_at_hits.sum() / min(len(relevant), cutoff))
        results[cutoff] = {
            "ndcg": dcg / ideal_dcg if ideal_dcg else 0.0,
            "recall": hit_count / len(relevant),
            "precision": hit_count / cutoff,
            "hit_ratio": float(hit_count > 0),
            "mrr": 1.0 / (int(hit_positions[0]) + 1) if len(hit_positions) else 0.0,
            "map": ap,
        }
    return results


def _ndcg_at_50(recommendations: np.ndarray, relevant: set[int]) -> float:
    return _user_metrics(recommendations, relevant, (50,))[50]["ndcg"]


def _best_two_model_weights(
    totals: dict[tuple[float, float], float], user_count: int
) -> tuple[tuple[float, float], float]:
    if user_count < 1:
        raise ValueError("cannot select fusion weights without validation users")
    means = {weights: score / user_count for weights, score in totals.items()}
    best = max(
        TWO_MODEL_WEIGHTS,
        key=lambda weights: (
            means[weights],
            -abs(weights[0] - 0.5),
            weights[0],
        ),
    )
    return best, means[best]


def _best_three_model_weights(
    totals: dict[tuple[float, float, float], float], user_count: int
) -> tuple[tuple[float, float, float], float]:
    if user_count < 1:
        raise ValueError("cannot select fusion weights without validation users")
    means = {weights: score / user_count for weights, score in totals.items()}
    best = max(
        THREE_MODEL_WEIGHTS,
        key=lambda weights: (
            means[weights],
            weights[2],
            weights[0],
            weights[1],
        ),
    )
    return best, means[best]


def _load_upstream(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int,
) -> dict[str, Any]:
    run_dir = processed_root / run_id
    split_dir = run_dir / f"split_{split_config}"
    retrieve_dir = split_dir / "retrieve" / f"seed_{seed}"
    manifest_path = run_dir / "manifest.json"
    retrieve_config_path = retrieve_dir / "model_config.json"
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    category_path = run_dir / "category_history.csv"
    for path in (
        manifest_path,
        retrieve_config_path,
        train_path,
        validation_path,
        category_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required Model comparison input not found: {path}")

    manifest = _read_json(manifest_path)
    retrieve_config = _read_json(retrieve_config_path)
    if (
        manifest.get("dataset") != "retailrocket"
        or manifest.get("run_id") != run_id
        or manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION
    ):
        raise ValueError("preprocessing manifest identity/version does not match")
    if (
        retrieve_config.get("dataset") != "retailrocket"
        or retrieve_config.get("run_id") != run_id
        or retrieve_config.get("split_config") != split_config
        or retrieve_config.get("seed") != seed
        or retrieve_config.get("stage_version", 1) != RETRIEVE_STAGE_VERSION
    ):
        raise ValueError("Retrieve config identity/version does not match")

    category_hash = manifest.get("artifacts", {}).get("category_history.csv")
    if not category_hash or sha256_file(category_path) != category_hash:
        raise ValueError("category_history.csv hash differs from preprocessing manifest")
    retrieve_inputs = retrieve_config.get("training_inputs", {}).get("sha256", {})
    expected_manifest_hash = retrieve_inputs.get("preprocessing_manifest.json")
    if not expected_manifest_hash or sha256_file(manifest_path) != expected_manifest_hash:
        raise ValueError("preprocessing manifest hash differs from Retrieve config")
    for filename, path in (
        ("train.csv", train_path),
        ("validation.csv", validation_path),
    ):
        expected_hash = retrieve_inputs.get(filename)
        if not expected_hash or sha256_file(path) != expected_hash:
            raise ValueError(f"{filename} hash differs from Retrieve config")

    retrieve_files: dict[str, Path] = {}
    required_retrieve_files = [
        "als_bpr_candidates_union.csv",
        *(filename for pair in RETRIEVE_EMBEDDINGS.values() for filename in pair),
    ]
    for filename in required_retrieve_files:
        retrieve_files[filename] = _verify_declared_artifact(
            retrieve_dir, retrieve_config, filename
        )
    candidate_union = pd.read_csv(retrieve_files["als_bpr_candidates_union.csv"])
    _validate_pair_frame(candidate_union, "Retrieve candidate union")
    required_candidate_columns = {"als_score", "bpr_score"}
    if not required_candidate_columns.issubset(candidate_union.columns):
        raise ValueError("Retrieve candidate union is missing ALS/BPR scores")
    if candidate_union[["als_score", "bpr_score"]].isna().any().any():
        raise ValueError("Retrieve candidate union contains null scores")
    if not np.isfinite(
        candidate_union[["als_score", "bpr_score"]].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Retrieve candidate union contains non-finite scores")

    train = pd.read_csv(train_path, usecols=["user_id"])
    validation = pd.read_csv(
        validation_path,
        usecols=["user_id", "item_id", "event_type"],
    )
    truth = _validation_truth(validation)
    if not truth:
        raise ValueError("validation.csv contains no positive users")
    warm_user_ids = set(train["user_id"].astype(int).unique())

    model_embeddings: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for model_name, filenames in RETRIEVE_EMBEDDINGS.items():
        user_ids, user_values = _load_embeddings(
            retrieve_files[filenames[0]], "user_id", "factor_"
        )
        item_ids, item_values = _load_embeddings(
            retrieve_files[filenames[1]], "item_id", "factor_"
        )
        model_embeddings[model_name] = {
            "users": (user_ids, user_values),
            "items": (item_ids, item_values),
        }
    catalog_ids = model_embeddings["ALS"]["items"][0]
    if not np.array_equal(
        catalog_ids, model_embeddings["BPR"]["items"][0]
    ):
        raise ValueError("ALS and BPR item catalogs differ")
    if not warm_user_ids.issubset(
        set(model_embeddings["ALS"]["users"][0])
    ) or not warm_user_ids.issubset(set(model_embeddings["BPR"]["users"][0])):
        raise ValueError("Retrieve embeddings are missing train users")
    for model_name in RETRIEVE_EMBEDDINGS:
        user_ids, user_values = model_embeddings[model_name]["users"]
        item_ids, item_values = model_embeddings[model_name]["items"]
        if user_values.shape[1] != item_values.shape[1]:
            raise ValueError(f"{model_name} user/item embedding dimensions differ")
    if not np.array_equal(
        model_embeddings["ALS"]["users"][0],
        model_embeddings["BPR"]["users"][0],
    ):
        raise ValueError("ALS and BPR user catalogs differ")
    _validate_retrieve_scores(candidate_union, model_embeddings)

    rank_root = split_dir / "rank"
    rank_models: dict[str, dict[str, Any]] = {}
    rank_artifact_hashes: dict[str, dict[str, str]] = {}
    expected_rank_inputs = {
        "train.csv": sha256_file(train_path),
        "validation.csv": sha256_file(validation_path),
        "category_history.csv": sha256_file(category_path),
        "preprocessing_manifest.json": sha256_file(manifest_path),
        "retrieve_model_config.json": sha256_file(retrieve_config_path),
        "candidate_union.csv": sha256_file(retrieve_files["als_bpr_candidates_union.csv"]),
    }
    expected_union_pairs = candidate_union[["user_id", "item_id"]].sort_values(
        ["user_id", "item_id"], kind="stable"
    ).reset_index(drop=True)
    expected_union_scores = candidate_union.sort_values(
        ["user_id", "item_id"], kind="stable"
    ).reset_index(drop=True)
    reference_rank_users: np.ndarray | None = None
    reference_rank_items: np.ndarray | None = None
    reference_rank_dimension: int | None = None

    for loss_name in LOSS_CONFIGS:
        for graph_variant in GRAPH_VARIANTS:
            key = f"{loss_name}/{graph_variant}"
            rank_dir = rank_root / loss_name / graph_variant / f"seed_{seed}"
            config_path = rank_dir / "model_config.json"
            if not config_path.is_file():
                raise FileNotFoundError(f"required Rank config not found: {config_path}")
            rank_config = _read_json(config_path)
            if (
                rank_config.get("dataset") != "retailrocket"
                or rank_config.get("run_id") != run_id
                or rank_config.get("split_config") != split_config
                or rank_config.get("seed") != seed
                or rank_config.get("loss") != loss_name
                or rank_config.get("graph_variant") != graph_variant
                or rank_config.get("stage_version", 1) != RANK_STAGE_VERSION
            ):
                raise ValueError(f"Rank config identity/version does not match: {config_path}")
            rank_inputs = rank_config.get("training_inputs", {}).get("sha256", {})
            if any(
                rank_inputs.get(name) != expected_hash
                for name, expected_hash in expected_rank_inputs.items()
            ):
                raise ValueError(
                    f"{key} Rank inputs differ from current Retrieve/preprocessing artifacts"
                )
            if rank_config.get("selection", {}).get("test_used_for_selection") is not False:
                raise ValueError(f"{key} Rank checkpoint selection used test data")
            for filename in RANK_REQUIRED_ARTIFACTS:
                _verify_declared_artifact(rank_dir, rank_config, filename)
            rank_artifact_hashes[key] = {
                "model_config.json": sha256_file(config_path),
                **{
                    filename: rank_config["artifacts"][filename]
                    for filename in RANK_REQUIRED_ARTIFACTS
                },
            }

            rank_scores = pd.read_csv(
                rank_dir / "candidate_scores.csv",
                usecols=["user_id", "item_id", "als_score", "bpr_score", "gnn_score"],
            )
            _validate_pair_frame(rank_scores, f"{key} Rank candidates")
            score_values = rank_scores[
                ["als_score", "bpr_score", "gnn_score"]
            ].to_numpy(dtype=np.float64)
            if not np.isfinite(score_values).all():
                raise ValueError(f"{key} Rank candidates contain invalid scores")
            sorted_rank_pairs = rank_scores[["user_id", "item_id"]].sort_values(
                ["user_id", "item_id"], kind="stable"
            ).reset_index(drop=True)
            if not sorted_rank_pairs.equals(expected_union_pairs):
                raise ValueError(
                    f"{key} Rank candidate pairs differ from current Retrieve union"
                )
            sorted_rank_scores = rank_scores.sort_values(
                ["user_id", "item_id"], kind="stable"
            ).reset_index(drop=True)
            for column in ("als_score", "bpr_score"):
                if not np.allclose(
                    sorted_rank_scores[column].to_numpy(dtype=np.float64),
                    expected_union_scores[column].to_numpy(dtype=np.float64),
                    rtol=1e-7,
                    atol=1e-8,
                ):
                    raise ValueError(
                        f"{key} Rank {column} differs from Retrieve candidate scores"
                    )

            user_ids, user_values = _load_embeddings(
                rank_dir / "user_embeddings.csv", "user_id", "embedding_"
            )
            item_ids, item_values = _load_embeddings(
                rank_dir / "item_embeddings.csv", "item_id", "embedding_"
            )
            if not np.array_equal(user_ids, model_embeddings["ALS"]["users"][0]):
                raise ValueError(f"{key} LightGCN user catalog differs from Retrieve")
            if not np.array_equal(item_ids, catalog_ids):
                raise ValueError(f"{key} LightGCN item catalog differs from Retrieve")
            if item_values.shape[1] != user_values.shape[1]:
                raise ValueError(f"{key} LightGCN embedding dimensions differ")
            if reference_rank_users is None:
                reference_rank_users = user_ids
                reference_rank_items = item_ids
                reference_rank_dimension = user_values.shape[1]
            elif (
                not np.array_equal(user_ids, reference_rank_users)
                or not np.array_equal(item_ids, reference_rank_items)
                or user_values.shape[1] != reference_rank_dimension
            ):
                raise ValueError("Rank variants have incompatible embedding catalogs")
            rank_models[key] = {
                "user_ids": user_ids,
                "user_values": user_values,
                "item_ids": item_ids,
                "item_values": item_values,
                "scores": rank_scores,
                "config": rank_config,
            }

    reference_parameters: dict[str, Any] | None = None
    for rank_model in rank_models.values():
        parameters = rank_model["config"].get("model_parameters", {})
        comparable = {
            key: parameters.get(key)
            for key in (
                "embedding_dim",
                "layers",
                "edge_dropout",
                "optimizer",
                "learning_rate",
                "batch_size",
                "max_epochs",
                "min_epochs",
                "patience",
            )
        }
        if reference_parameters is None:
            reference_parameters = comparable
        elif comparable != reference_parameters:
            raise ValueError("Rank loss/graph variants use mismatched parameters")

    return {
        "run_dir": run_dir,
        "split_dir": split_dir,
        "retrieve_dir": retrieve_dir,
        "manifest_path": manifest_path,
        "retrieve_config_path": retrieve_config_path,
        "train_path": train_path,
        "validation_path": validation_path,
        "category_path": category_path,
        "retrieve_config": retrieve_config,
        "manifest": manifest,
        "candidate_union": candidate_union,
        "model_embeddings": model_embeddings,
        "rank_models": rank_models,
        "rank_artifact_hashes": rank_artifact_hashes,
        "truth": truth,
        "warm_user_ids": warm_user_ids,
        "catalog_ids": catalog_ids,
    }


def _score_user(
    user_id: int,
    model_embeddings: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    rank_models: dict[str, dict[str, Any]],
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for model_name, embeddings in model_embeddings.items():
        user_ids, user_values = embeddings["users"]
        item_ids, item_values = embeddings["items"]
        user_index = int(np.searchsorted(user_ids, user_id))
        if user_index >= len(user_ids) or user_ids[user_index] != user_id:
            continue
        result[model_name] = item_values @ user_values[user_index]
    for key, model in rank_models.items():
        user_index = int(np.searchsorted(model["user_ids"], user_id))
        if user_index >= len(model["user_ids"]) or model["user_ids"][user_index] != user_id:
            continue
        result[key] = model["item_values"] @ model["user_values"][user_index]
    return result


def _select_lightgcn_variant(
    totals: dict[str, float], user_count: int
) -> tuple[str, float]:
    if user_count < 1:
        raise ValueError("cannot select LightGCN without validation users")
    means = {key: value / user_count for key, value in totals.items()}
    best = max(
        (f"{loss}/{graph}" for loss in LOSS_CONFIGS for graph in GRAPH_VARIANTS),
        key=lambda key: means[key],
    )
    return best, means[best]


def _selection_score_totals() -> dict[str, Any]:
    return {
        "lightgcn": {f"{loss}/{graph}": 0.0 for loss in LOSS_CONFIGS for graph in GRAPH_VARIANTS},
        "als_bpr": {weights: 0.0 for weights in TWO_MODEL_WEIGHTS},
        "hybrid_by_lightgcn": {
            key: {weights: 0.0 for weights in THREE_MODEL_WEIGHTS}
            for key in (f"{loss}/{graph}" for loss in LOSS_CONFIGS for graph in GRAPH_VARIANTS)
        },
    }


def _select_fusions_for_protocol(
    totals: dict[str, Any], user_count: int
) -> dict[str, Any]:
    als_bpr_weights, als_bpr_ndcg = _best_two_model_weights(
        totals["als_bpr"], user_count
    )
    hybrid_weights, hybrid_ndcg = _best_three_model_weights(
        totals["hybrid"], user_count
    )
    return {
        "als_bpr": {
            "weights": {
                "w_als": als_bpr_weights[0],
                "w_bpr": als_bpr_weights[1],
                "w_gnn": 0.0,
            },
            "validation_ndcg_at_50": als_bpr_ndcg,
        },
        "hybrid": {
            "weights": {
                "w_als": hybrid_weights[0],
                "w_bpr": hybrid_weights[1],
                "w_gnn": hybrid_weights[2],
            },
            "validation_ndcg_at_50": hybrid_ndcg,
        },
    }


def run_model_comparison(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int = 42,
) -> Path:
    if split_config not in {"80-10-10", "70-10-20"}:
        raise ValueError("split_config must be 80-10-10 or 70-10-20")
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    processed_root = Path(processed_root)
    upstream = _load_upstream(processed_root, run_id, split_config, seed)
    truth: dict[int, set[int]] = upstream["truth"]
    user_ids = sorted(truth)
    warm_user_ids = upstream["warm_user_ids"]
    warm_users = [user_id for user_id in user_ids if user_id in warm_user_ids]
    if not warm_users:
        raise ValueError("validation has no positive warm users")

    catalog_ids: np.ndarray = upstream["catalog_ids"]
    model_embeddings = upstream["model_embeddings"]
    rank_models = upstream["rank_models"]
    union = upstream["candidate_union"]
    union_by_user = {
        int(user_id): group.sort_values("item_id", kind="stable")
        for user_id, group in union.groupby("user_id", sort=True)
    }
    shared_by_variant: dict[str, dict[int, pd.DataFrame]] = {}
    for key, rank_model in rank_models.items():
        merged = union[["user_id", "item_id", "als_score", "bpr_score"]].merge(
            rank_model["scores"][["user_id", "item_id", "gnn_score"]],
            on=["user_id", "item_id"],
            how="left",
            validate="one_to_one",
            sort=False,
        )
        if merged["gnn_score"].isna().any():
            raise ValueError(f"{key} has missing shared-candidate GNN scores")
        shared_by_variant[key] = {
            int(user_id): group.sort_values("item_id", kind="stable")
            for user_id, group in merged.groupby("user_id", sort=True)
        }

    protocol_rankings: dict[str, dict[str, dict[int, np.ndarray]]] = {
        protocol: {
            model_name: {user_id: np.empty(0, dtype=np.int64) for user_id in user_ids}
            for model_name in MODEL_NAMES
        }
        for protocol in PROTOCOLS
    }
    all_catalog_lightgcn_rankings = {
        key: {user_id: np.empty(0, dtype=np.int64) for user_id in user_ids}
        for key in rank_models
    }
    selection_totals = {
        protocol: _selection_score_totals() for protocol in PROTOCOLS
    }
    candidate_counts = {
        protocol: {user_id: 0 for user_id in user_ids} for protocol in PROTOCOLS
    }
    candidate_recalls = {
        protocol: {user_id: 0.0 for user_id in user_ids} for protocol in PROTOCOLS
    }
    union_candidate_counts = {user_id: 0 for user_id in user_ids}
    union_candidate_recalls = {user_id: 0.0 for user_id in user_ids}
    all_scope_count = len(user_ids)
    input_hashes = {
        "train.csv": sha256_file(upstream["train_path"]),
        "validation.csv": sha256_file(upstream["validation_path"]),
        "preprocessing_manifest.json": sha256_file(upstream["manifest_path"]),
        "category_history.csv": sha256_file(upstream["category_path"]),
        "retrieve_model_config.json": sha256_file(upstream["retrieve_config_path"]),
        "retrieve_artifacts": {
            filename: upstream["retrieve_config"]["artifacts"][filename]
            for filename in (
                "als_bpr_candidates_union.csv",
                *(filename for pair in RETRIEVE_EMBEDDINGS.values() for filename in pair),
            )
        },
        "rank_artifacts": upstream["rank_artifact_hashes"],
    }
    output_dir = upstream["split_dir"] / "model_comparison" / f"seed_{seed}"
    code_hash = sha256_code(Path(__file__).resolve().parent)
    static_expected_fields = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "split_config": split_config,
        "seed": seed,
        "phase": "model_comparison",
        "experiment_phase": "base",
        "stage_version": MODEL_COMPARISON_STAGE_VERSION,
        "evaluation_split": "validation",
        "protocols": list(PROTOCOLS),
        "models": list(MODEL_NAMES),
        "cutoffs": list(K_VALUES),
        "scopes": ["all_users", "warm_users"],
        "inventory_enabled": False,
        "inputs": input_hashes,
    }
    if output_dir.exists():
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage="Model comparison",
            expected_fields=static_expected_fields,
        ):
            raise RuntimeError("Model comparison output unexpectedly disappeared")
        print(f"Reusing verified Model comparison artifacts: {output_dir}")
        return output_dir

    started = time.perf_counter()
    for user_id in warm_users:
        relevant = truth[user_id]
        catalog_scores = _score_user(user_id, model_embeddings, rank_models)
        if len(catalog_scores) != 2 + len(LOSS_CONFIGS) * len(GRAPH_VARIANTS):
            raise ValueError(f"missing model embedding scores for warm user {user_id}")

        protocol_rankings["all_catalog"]["ALS"][user_id] = _rank_items(
            catalog_ids, catalog_scores["ALS"]
        )
        protocol_rankings["all_catalog"]["BPR"][user_id] = _rank_items(
            catalog_ids, catalog_scores["BPR"]
        )
        selection_totals["all_catalog"]["lightgcn"] = {
            key: value
            + _ndcg_at_50(
                _rank_items(catalog_ids, catalog_scores[key], 50), relevant
            )
            for key, value in selection_totals["all_catalog"]["lightgcn"].items()
        }
        for key in selection_totals["all_catalog"]["lightgcn"]:
            all_catalog_lightgcn_rankings[key][user_id] = _rank_items(
                catalog_ids, catalog_scores[key]
            )
        als_normalized = _normalized(catalog_scores["ALS"])
        bpr_normalized = _normalized(catalog_scores["BPR"])
        selection_totals["all_catalog"]["als_bpr"] = {
            weights: total
            + _ndcg_at_50(
                _rank_items(
                    catalog_ids,
                    weights[0] * als_normalized + weights[1] * bpr_normalized,
                    50,
                ),
                relevant,
            )
            for weights, total in selection_totals["all_catalog"]["als_bpr"].items()
        }

        union_group = union_by_user.get(user_id)
        if union_group is None:
            union_items = np.empty(0, dtype=np.int64)
            union_als = union_bpr = np.empty(0, dtype=np.float64)
            union_gnn_by_key = {
                key: np.empty(0, dtype=np.float64) for key in rank_models
            }
        else:
            union_items = union_group["item_id"].to_numpy(dtype=np.int64)
            union_indices = np.searchsorted(catalog_ids, union_items)
            if (
                len(union_indices)
                and (
                    union_indices.max() >= len(catalog_ids)
                    or not np.array_equal(catalog_ids[union_indices], union_items)
                )
            ):
                raise ValueError("Retrieve union contains items outside the train catalog")
            union_als = catalog_scores["ALS"][union_indices]
            union_bpr = catalog_scores["BPR"][union_indices]
            union_gnn_by_key = {
                key: catalog_scores[key][union_indices] for key in rank_models
            }
        als_norm_union = _normalized(union_als)
        bpr_norm_union = _normalized(union_bpr)
        for gnn_key, totals in selection_totals["all_catalog"][
            "hybrid_by_lightgcn"
        ].items():
            selection_totals["all_catalog"]["hybrid_by_lightgcn"][gnn_key] = {
                weights: total
                + _ndcg_at_50(
                    _rank_items(
                        union_items,
                        weights[0] * als_norm_union
                        + weights[1] * bpr_norm_union
                        + weights[2] * _normalized(union_gnn_by_key[gnn_key]),
                        50,
                    ),
                    relevant,
                )
                for weights, total in totals.items()
            }
        candidate_counts["all_catalog"][user_id] = len(catalog_ids)
        catalog_relevant = relevant.intersection(map(int, catalog_ids))
        candidate_recalls["all_catalog"][user_id] = len(catalog_relevant) / len(relevant)

        shared_group = union_group
        if shared_group is None:
            continue
        shared_items = shared_group["item_id"].to_numpy(dtype=np.int64)
        shared_als = shared_group["als_score"].to_numpy(dtype=np.float64)
        shared_bpr = shared_group["bpr_score"].to_numpy(dtype=np.float64)
        shared_rank_scores: dict[str, np.ndarray] = {}
        for key, model in rank_models.items():
            shared_variant_group = shared_by_variant[key].get(user_id)
            if shared_variant_group is None:
                raise ValueError(f"{key} has no candidate rows for warm user {user_id}")
            shared_rank_scores[key] = shared_variant_group[
                "gnn_score"
            ].to_numpy(dtype=np.float64)
            selection_totals["shared_candidate"]["lightgcn"][key] += _ndcg_at_50(
                _rank_items(shared_items, shared_rank_scores[key], 50), relevant
            )
        shared_als_norm = _normalized(shared_als)
        shared_bpr_norm = _normalized(shared_bpr)
        selection_totals["shared_candidate"]["als_bpr"] = {
            weights: total
            + _ndcg_at_50(
                _rank_items(
                    shared_items,
                    weights[0] * shared_als_norm + weights[1] * shared_bpr_norm,
                    50,
                ),
                relevant,
            )
            for weights, total in selection_totals["shared_candidate"][
                "als_bpr"
            ].items()
        }
        for gnn_key, totals in selection_totals["shared_candidate"][
            "hybrid_by_lightgcn"
        ].items():
            selection_totals["shared_candidate"]["hybrid_by_lightgcn"][gnn_key] = {
                weights: total
                + _ndcg_at_50(
                    _rank_items(
                        shared_items,
                        weights[0] * shared_als_norm
                        + weights[1] * shared_bpr_norm
                        + weights[2] * _normalized(shared_rank_scores[gnn_key]),
                        50,
                    ),
                    relevant,
                )
                for weights, total in totals.items()
            }
        candidate_counts["shared_candidate"][user_id] = len(shared_items)
        candidate_recalls["shared_candidate"][user_id] = (
            len(set(map(int, shared_items)).intersection(relevant)) / len(relevant)
        )
        union_candidate_counts[user_id] = len(shared_items)
        union_candidate_recalls[user_id] = candidate_recalls["shared_candidate"][
            user_id
        ]

    selection: dict[str, Any] = {}
    for protocol in PROTOCOLS:
        lightgcn_key, lightgcn_ndcg = _select_lightgcn_variant(
            selection_totals[protocol]["lightgcn"], all_scope_count
        )
        selection_totals[protocol]["hybrid"] = selection_totals[protocol][
            "hybrid_by_lightgcn"
        ][lightgcn_key]
        fusion = _select_fusions_for_protocol(
            selection_totals[protocol], all_scope_count
        )
        selection[protocol] = {
            "lightgcn": {
                "loss": lightgcn_key.split("/", maxsplit=1)[0],
                "graph_variant": lightgcn_key.split("/", maxsplit=1)[1],
                "validation_ndcg_at_50": lightgcn_ndcg,
            },
            **fusion,
            "selection_metric": "validation all_users NDCG@50",
            "test_used_for_selection": False,
        }
    protocol_rankings["all_catalog"]["LightGCN"] = all_catalog_lightgcn_rankings[
        max(
            selection_totals["all_catalog"]["lightgcn"],
            key=selection_totals["all_catalog"]["lightgcn"].get,
        )
    ]

    for user_id in warm_users:
        relevant = truth[user_id]
        scores = _score_user(user_id, model_embeddings, rank_models)
        for protocol in PROTOCOLS:
            selected = selection[protocol]
            lightgcn_key = (
                f"{selected['lightgcn']['loss']}/"
                f"{selected['lightgcn']['graph_variant']}"
            )
            if protocol == "all_catalog":
                items = catalog_ids
                als = scores["ALS"]
                bpr = scores["BPR"]
                gnn = scores[lightgcn_key]
                protocol_rankings[protocol]["ALS+BPR"][user_id] = _rank_items(
                    items,
                    selected["als_bpr"]["weights"]["w_als"] * _normalized(als)
                    + selected["als_bpr"]["weights"]["w_bpr"] * _normalized(bpr),
                )
                union_group = union_by_user.get(user_id)
                if union_group is None:
                    protocol_rankings[protocol]["Hybrid"][user_id] = np.empty(
                        0, dtype=np.int64
                    )
                else:
                    union_items = union_group["item_id"].to_numpy(dtype=np.int64)
                    union_indices = np.searchsorted(catalog_ids, union_items)
                    hybrid_weights = selected["hybrid"]["weights"]
                    protocol_rankings[protocol]["Hybrid"][user_id] = _rank_items(
                        union_items,
                        hybrid_weights["w_als"]
                        * _normalized(als[union_indices])
                        + hybrid_weights["w_bpr"]
                        * _normalized(bpr[union_indices])
                        + hybrid_weights["w_gnn"]
                        * _normalized(gnn[union_indices]),
                    )
                protocol_rankings[protocol]["LightGCN"][user_id] = _rank_items(
                    catalog_ids, scores[lightgcn_key]
                )
            else:
                group = union_by_user.get(user_id)
                if group is None:
                    continue
                shared_group = shared_by_variant[lightgcn_key].get(user_id)
                if shared_group is None:
                    raise ValueError(f"{lightgcn_key} has no candidates for user {user_id}")
                items = shared_group["item_id"].to_numpy(dtype=np.int64)
                als = shared_group["als_score"].to_numpy(dtype=np.float64)
                bpr = shared_group["bpr_score"].to_numpy(dtype=np.float64)
                gnn = shared_group["gnn_score"].to_numpy(dtype=np.float64)
                protocol_rankings[protocol]["ALS+BPR"][user_id] = _rank_items(
                    items,
                    selected["als_bpr"]["weights"]["w_als"] * _normalized(als)
                    + selected["als_bpr"]["weights"]["w_bpr"] * _normalized(bpr),
                )
                hybrid_weights = selected["hybrid"]["weights"]
                protocol_rankings[protocol]["Hybrid"][user_id] = _rank_items(
                    items,
                    hybrid_weights["w_als"] * _normalized(als)
                    + hybrid_weights["w_bpr"] * _normalized(bpr)
                    + hybrid_weights["w_gnn"] * _normalized(gnn),
                )
                protocol_rankings[protocol]["LightGCN"][user_id] = _rank_items(
                    items, gnn
                )

    for protocol in PROTOCOLS:
        for user_id in user_ids:
            if user_id not in warm_user_ids:
                candidate_counts[protocol][user_id] = 0
                candidate_recalls[protocol][user_id] = 0.0

    metric_rows: list[dict[str, Any]] = []
    per_user_rows: list[dict[str, Any]] = []
    scopes = {
        "all_users": user_ids,
        "warm_users": warm_users,
    }
    for protocol in PROTOCOLS:
        for model_name in MODEL_NAMES:
            model_meta = {"loss": "", "graph_variant": ""}
            if model_name in ("LightGCN", "Hybrid"):
                model_meta.update(
                    loss=selection[protocol]["lightgcn"]["loss"],
                    graph_variant=selection[protocol]["lightgcn"]["graph_variant"],
                )
            for scope, scope_user_ids in scopes.items():
                metric_values: dict[int, dict[str, list[float]]] = {
                    cutoff: {metric: [] for metric in METRIC_COLUMNS}
                    for cutoff in K_VALUES
                }
                recommended_by_k: dict[int, set[int]] = {
                    cutoff: set() for cutoff in K_VALUES
                }
                candidate_count_values: list[int] = []
                union_size_values: list[int] = []
                for user_id in scope_user_ids:
                    recommendations = protocol_rankings[protocol][model_name][user_id]
                    user_metrics = _user_metrics(recommendations, truth[user_id])
                    candidate_count = candidate_counts[protocol][user_id]
                    candidate_recall = candidate_recalls[protocol][user_id]
                    if protocol == "all_catalog" and model_name == "Hybrid":
                        candidate_count = union_candidate_counts[user_id]
                        candidate_recall = union_candidate_recalls[user_id]
                    candidate_count_values.append(candidate_count)
                    union_size_values.append(union_candidate_counts[user_id])
                    for cutoff in K_VALUES:
                        values = user_metrics[cutoff]
                        values["coverage"] = (
                            len(set(map(int, recommendations[:cutoff]))) / len(catalog_ids)
                        )
                        values["candidate_recall"] = candidate_recall
                        for metric in METRIC_COLUMNS:
                            metric_values[cutoff][metric].append(values[metric])
                        recommended_by_k[cutoff].update(
                            map(int, recommendations[:cutoff])
                        )
                        per_user_rows.append(
                            {
                                "dataset": "retailrocket",
                                "run_id": run_id,
                                "experiment_phase": "base",
                                "split_config": split_config,
                                "evaluation_split": "validation",
                                "seed": seed,
                                "comparison_protocol": protocol,
                                "model": model_name,
                                **model_meta,
                                "ablation": "",
                                "scope": scope,
                                "inventory_enabled": False,
                                "gamma": 1.0,
                                "k": cutoff,
                                "user_id": user_id,
                                "is_warm": user_id in warm_user_ids,
                                "positive_count": len(truth[user_id]),
                                "candidate_count": candidate_count,
                                **values,
                            }
                        )
                for cutoff in K_VALUES:
                    metrics = {
                        metric: float(np.mean(metric_values[cutoff][metric]))
                        for metric in METRIC_COLUMNS
                        if metric != "coverage"
                    }
                    metrics["coverage"] = len(recommended_by_k[cutoff]) / len(catalog_ids)
                    metric_rows.append(
                        {
                            "dataset": "retailrocket",
                            "run_id": run_id,
                            "experiment_phase": "base",
                            "split_config": split_config,
                            "evaluation_split": "validation",
                            "seed": seed,
                            "comparison_protocol": protocol,
                            "model": model_name,
                            **model_meta,
                            "ablation": "",
                            "scope": scope,
                            "inventory_enabled": False,
                            "gamma": 1.0,
                            "k": cutoff,
                            "mean_candidate_count": float(
                                np.mean(candidate_count_values)
                            ),
                            "mean_union_size": float(np.mean(union_size_values)),
                            **metrics,
                        }
                    )

    elapsed_seconds = time.perf_counter() - started

    elapsed_seconds = time.perf_counter() - started
    run_config = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "split_config": split_config,
        "seed": seed,
        "phase": "model_comparison",
        "experiment_phase": "base",
        "stage_version": MODEL_COMPARISON_STAGE_VERSION,
        "evaluation_split": "validation",
        "protocols": list(PROTOCOLS),
        "models": list(MODEL_NAMES),
        "cutoffs": list(K_VALUES),
        "scopes": list(scopes),
        "inventory_enabled": False,
        "inputs": input_hashes,
        "selection": selection,
        "selection_rule": {
            "metric": "validation all_users NDCG@50",
            "lightgcn": "best loss/graph variant, stable LOSS_CONFIGS/GRAPH_VARIANTS order for ties",
            "als_bpr_weights": "0.1 grid; ties prefer weights nearest to 0.5 then higher ALS",
            "hybrid_weights": "0.1 simplex grid; ties prefer higher LightGCN, then ALS, then BPR",
            "test_used_for_selection": False,
        },
        "code_sha256": code_hash,
    }
    canonical_config = json.dumps(
        run_config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    config_hash = hashlib.sha256(canonical_config).hexdigest()
    run_config["experiment_config_sha256"] = config_hash
    run_config["timing_seconds"] = {"evaluation_and_selection": elapsed_seconds}
    for frame in (metric_rows, per_user_rows):
        for row in frame:
            row["experiment_config_sha256"] = config_hash

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    try:
        metrics_frame = pd.DataFrame(metric_rows)
        per_user_frame = pd.DataFrame(per_user_rows)
        for filename, frame in (
            ("model_comparison.csv", metrics_frame),
            ("experiment_metrics.csv", metrics_frame),
            ("per_user_metrics.csv", per_user_frame),
        ):
            frame.to_csv(
                temp_dir / filename,
                index=False,
                lineterminator="\n",
                float_format="%.9g",
            )
        run_config["artifacts"] = {
            path.name: sha256_file(path)
            for path in sorted(temp_dir.glob("*.csv"))
        }
        run_config["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        (temp_dir / "model_config.json").write_text(
            json.dumps(
                run_config, indent=2, ensure_ascii=False, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )
        _publish_run_directory(temp_dir, output_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
    return output_dir
