"""Event-time as-of inventory evaluation for validation sensitivity and test comparison."""

from __future__ import annotations

from dataclasses import dataclass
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
    from .candidate_analysis import DEFAULT_CANDIDATE_K, rank_factor_candidates
    from .model_comparison import (
        MODEL_COMPARISON_STAGE_VERSION,
        _load_embeddings,
        _normalized,
        _read_json,
        _validate_pair_frame,
        _verify_declared_artifact,
    )
    from .preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from .progress import ProgressReporter
    from .rank import RANK_STAGE_VERSION
    from .retrieve import POSITIVE_EVENTS, RETRIEVE_STAGE_VERSION
else:
    from candidate_analysis import DEFAULT_CANDIDATE_K, rank_factor_candidates
    from model_comparison import (
        MODEL_COMPARISON_STAGE_VERSION,
        _load_embeddings,
        _normalized,
        _read_json,
        _validate_pair_frame,
        _verify_declared_artifact,
    )
    from preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from progress import ProgressReporter
    from rank import RANK_STAGE_VERSION
    from retrieve import POSITIVE_EVENTS, RETRIEVE_STAGE_VERSION


INVENTORY_STAGE_VERSION = 1
K_VALUES = (5, 10, 20, *range(30, 201, 10))
VALIDATION_GAMMAS = (0.5, 1.0, 1.5, 2.0)
TEST_FIXED_GAMMA = 1.5
RECOMMENDATION_TOP_K = max(K_VALUES)
ALLOWED_EVENTS = {"view", "addtocart", "transaction"}
AVAILABILITY_STATUSES = {"available", "unavailable", "unknown"}
INVENTORY_HISTORY_REQUIRED = (
    "timestamp",
    "item_id",
    "available",
    "availability_status",
    "source_file",
    "source_row_index",
)
SNAPSHOT_COLUMNS = (
    "query_id",
    "user_id",
    "test_timestamp",
    "item_id",
    "available",
    "availability_status",
    "property_timestamp",
)
QUERY_METRIC_COLUMNS = (
    "dataset",
    "run_id",
    "split_config",
    "seed",
    "loss",
    "scope",
    "inventory_enabled",
    "gamma",
    "k",
    "query_count",
    "user_count",
    "ndcg",
    "recall",
    "precision",
    "hit_ratio",
    "mrr",
    "map",
    "coverage",
    "experiment_phase",
    "evaluation_split",
    "graph_variant",
    "experiment_config_sha256",
)
RECOMMENDATION_COLUMNS = (
    "query_id",
    "user_id",
    "test_timestamp",
    "inventory_enabled",
    "gamma",
    "item_id",
    "available",
    "availability_status",
    "property_timestamp",
    "base_score",
    "inventory_score",
    "rank",
)
PAIRED_METRICS = ("ndcg", "recall", "precision", "hit_ratio")
PER_QUERY_COLUMNS = (
    "dataset",
    "run_id",
    "experiment_phase",
    "split_config",
    "evaluation_split",
    "seed",
    "loss",
    "graph_variant",
    "gamma",
    "scope",
    "k",
    "query_id",
    "user_id",
    "test_timestamp",
    "is_warm",
    "positive_count",
    "candidate_count",
    "available_candidate_count",
    "unavailable_candidate_count",
    "unknown_candidate_count",
    "ndcg_off",
    "ndcg_on",
    "ndcg_delta",
    "recall_off",
    "recall_on",
    "recall_delta",
    "precision_off",
    "precision_on",
    "precision_delta",
    "hit_ratio_off",
    "hit_ratio_on",
    "hit_ratio_delta",
    "experiment_config_sha256",
)
PAIRED_SUMMARY_COLUMNS = (
    "dataset",
    "run_id",
    "experiment_phase",
    "split_config",
    "evaluation_split",
    "seed",
    "loss",
    "graph_variant",
    "gamma",
    "scope",
    "k",
    "metric",
    "off_mean",
    "on_mean",
    "delta_mean",
    "delta_std",
    "paired_query_count",
    "user_count",
    "experiment_config_sha256",
)
_DISCOUNTS = 1.0 / np.log2(np.arange(2, RECOMMENDATION_TOP_K + 2, dtype=np.float64))
_IDEAL_DCG_CUMSUM = np.concatenate(([0.0], np.cumsum(_DISCOUNTS)))


@dataclass(frozen=True)
class EventQuery:
    query_id: str
    user_id: int
    timestamp: int
    is_warm: bool
    relevant: frozenset[int]


def _manifest_artifact_hash(manifest: dict[str, Any], *parts: str) -> str | None:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        return None
    candidates = (
        str(Path(*parts)),
        "/".join(parts),
        "\\".join(parts),
    )
    for key in candidates:
        value = artifacts.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _require_integer_series(series: pd.Series, name: str, source: str) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64)
    if (
        numeric.isna().any()
        or not np.isfinite(values).all()
        or not np.equal(values, np.floor(values)).all()
        or values.min() < np.iinfo(np.int64).min
        or values.max() > np.iinfo(np.int64).max
    ):
        raise ValueError(f"{source} has invalid integer {name} values")
    return numeric.to_numpy(dtype=np.int64)


def _prepare_inventory_history(inventory_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        inventory_path,
        dtype={
            "availability_status": "string",
            "source_file": "string",
        },
    )
    missing = set(INVENTORY_HISTORY_REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError(
            f"inventory_history.csv is missing required columns: {sorted(missing)}"
        )
    if frame.empty:
        return pd.DataFrame(
            {
                "property_timestamp": pd.Series(dtype="int64"),
                "item_id": pd.Series(dtype="int64"),
                "available": pd.Series(dtype="Int64"),
                "availability_status": pd.Series(dtype="object"),
            }
        )

    timestamps = _require_integer_series(
        frame["timestamp"], "timestamp", "inventory_history.csv"
    )
    item_ids = _require_integer_series(
        frame["item_id"], "item_id", "inventory_history.csv"
    )
    source_rows = _require_integer_series(
        frame["source_row_index"], "source_row_index", "inventory_history.csv"
    )
    if frame["source_file"].isna().any():
        raise ValueError("inventory_history.csv contains null source_file values")

    statuses = (
        frame["availability_status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )
    if statuses.isna().any() or not set(statuses.unique()).issubset(
        AVAILABILITY_STATUSES
    ):
        raise ValueError("inventory_history.csv contains unsupported availability_status")

    raw_available = pd.to_numeric(frame["available"], errors="coerce")
    available_values = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    is_available = statuses == "available"
    is_unavailable = statuses == "unavailable"
    is_unknown = statuses == "unknown"
    if (
        raw_available.loc[is_available].notna().any()
        and not raw_available.loc[is_available].dropna().eq(1).all()
    ):
        raise ValueError("inventory_history.csv has inconsistent available=1 status")
    if (
        raw_available.loc[is_unavailable].notna().any()
        and not raw_available.loc[is_unavailable].dropna().eq(0).all()
    ):
        raise ValueError("inventory_history.csv has inconsistent available=0 status")
    if raw_available.loc[is_unknown].notna().any():
        raise ValueError("inventory_history.csv unknown rows must have null available")

    available_values.loc[is_available] = 1
    available_values.loc[is_unavailable] = 0

    cleaned = pd.DataFrame(
        {
            "property_timestamp": timestamps,
            "item_id": item_ids,
            "available": available_values,
            "availability_status": statuses.astype(object),
            "source_file": frame["source_file"].astype(str),
            "source_row_index": source_rows,
        }
    )
    cleaned = cleaned.sort_values(
        ["item_id", "property_timestamp", "source_file", "source_row_index"],
        kind="stable",
    )
    deduplicated = cleaned.drop_duplicates(
        ["item_id", "property_timestamp"], keep="last"
    )
    return (
        deduplicated[
            ["property_timestamp", "item_id", "available", "availability_status"]
        ]
        .sort_values(["property_timestamp", "item_id"], kind="stable")
        .reset_index(drop=True)
    )


def _build_event_queries(
    interactions: pd.DataFrame,
    warm_user_ids: set[int],
    source_name: str,
) -> list[EventQuery]:
    required = {"timestamp", "user_id", "item_id", "event_type"}
    missing = required.difference(interactions.columns)
    if missing:
        raise ValueError(f"{source_name} is missing columns: {sorted(missing)}")
    if interactions.empty:
        raise ValueError(f"{source_name} contains no interactions")
    _require_integer_series(interactions["timestamp"], "timestamp", source_name)
    _require_integer_series(interactions["user_id"], "user_id", source_name)
    _require_integer_series(interactions["item_id"], "item_id", source_name)
    event_types = interactions["event_type"].astype(str).str.strip().str.lower()
    if not set(event_types.unique()).issubset(ALLOWED_EVENTS):
        raise ValueError(f"{source_name} contains unsupported event types")

    positives = interactions.loc[event_types.isin(POSITIVE_EVENTS)].copy()
    if positives.empty:
        raise ValueError(f"{source_name} contains no addtocart/transaction positives")
    positives["user_id"] = positives["user_id"].astype(np.int64)
    positives["timestamp"] = positives["timestamp"].astype(np.int64)
    positives["item_id"] = positives["item_id"].astype(np.int64)

    grouped_rows: list[tuple[int, int, frozenset[int]]] = []
    for (user_id, timestamp), group in positives.groupby(
        ["user_id", "timestamp"], sort=True
    ):
        grouped_rows.append(
            (
                int(timestamp),
                int(user_id),
                frozenset(map(int, group["item_id"].unique())),
            )
        )
    grouped_rows.sort(key=lambda row: (row[0], row[1]))
    queries = [
        EventQuery(
            query_id=f"{user_id}_{timestamp}",
            user_id=user_id,
            timestamp=timestamp,
            is_warm=user_id in warm_user_ids,
            relevant=relevant,
        )
        for timestamp, user_id, relevant in grouped_rows
    ]
    if not any(query.is_warm for query in queries):
        raise ValueError(f"{source_name} contains no positive queries from warm users")
    return queries


def _hybrid_scores(
    als_scores: np.ndarray,
    bpr_scores: np.ndarray,
    gnn_scores: np.ndarray,
    weights: dict[str, float],
) -> np.ndarray:
    return (
        weights["w_als"] * _normalized(als_scores)
        + weights["w_bpr"] * _normalized(bpr_scores)
        + weights["w_gnn"] * _normalized(gnn_scores)
    )


def _build_validation_user_candidates(
    candidate_union_path: Path,
    rank_scores_path: Path,
    warm_users: set[int],
    weights: dict[str, float],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    union = pd.read_csv(
        candidate_union_path,
        usecols=["user_id", "item_id", "als_score", "bpr_score"],
    )
    _validate_pair_frame(union, "Retrieve candidate union")
    rank_scores = pd.read_csv(
        rank_scores_path,
        usecols=["user_id", "item_id", "als_score", "bpr_score", "gnn_score"],
    )
    _validate_pair_frame(rank_scores, "Selected Rank candidate scores")

    union_sorted = union.sort_values(
        ["user_id", "item_id"], kind="stable"
    ).reset_index(drop=True)
    rank_sorted = rank_scores.sort_values(
        ["user_id", "item_id"], kind="stable"
    ).reset_index(drop=True)
    if not union_sorted[["user_id", "item_id"]].equals(
        rank_sorted[["user_id", "item_id"]]
    ):
        raise ValueError("Selected Rank candidate pairs differ from Retrieve union")
    for column in ("als_score", "bpr_score"):
        if not np.allclose(
            union_sorted[column].to_numpy(dtype=np.float64),
            rank_sorted[column].to_numpy(dtype=np.float64),
            rtol=1e-7,
            atol=1e-8,
        ):
            raise ValueError(f"Selected Rank {column} differs from Retrieve union")

    combined = union_sorted.copy()
    combined["gnn_score"] = rank_sorted["gnn_score"].to_numpy(dtype=np.float64)
    if not np.isfinite(
        combined[["als_score", "bpr_score", "gnn_score"]].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Validation candidate scores contain non-finite values")
    combined = combined.loc[combined["user_id"].isin(warm_users)].copy()

    candidates_by_user: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for user_id, group in combined.groupby("user_id", sort=True):
        ordered = group.sort_values("item_id", kind="stable")
        items = ordered["item_id"].to_numpy(dtype=np.int64)
        base_scores = _hybrid_scores(
            ordered["als_score"].to_numpy(dtype=np.float64),
            ordered["bpr_score"].to_numpy(dtype=np.float64),
            ordered["gnn_score"].to_numpy(dtype=np.float64),
            weights,
        )
        candidates_by_user[int(user_id)] = (items, base_scores)
    return candidates_by_user


def _build_test_user_candidates(
    warm_test_users: list[int],
    candidate_k: int,
    user_catalog: np.ndarray,
    catalog_ids: np.ndarray,
    als_users: np.ndarray,
    als_items: np.ndarray,
    bpr_users: np.ndarray,
    bpr_items: np.ndarray,
    gnn_users: np.ndarray,
    gnn_items: np.ndarray,
    weights: dict[str, float],
    progress: ProgressReporter,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    if not warm_test_users:
        return {}
    warm_user_ids = np.asarray(sorted(warm_test_users), dtype=np.int64)
    user_indices = np.searchsorted(user_catalog, warm_user_ids)
    if (user_indices >= len(user_catalog)).any() or not np.array_equal(
        user_catalog[user_indices], warm_user_ids
    ):
        raise ValueError("Warm test users are missing from model embedding catalog")

    als_indices, _ = rank_factor_candidates(
        warm_user_ids,
        user_indices,
        als_users,
        catalog_ids,
        als_items,
        k=candidate_k,
        on_batch=lambda current, total: progress.update(
            current,
            total * 2,
            "Scoring ALS Top-K for warm test users",
        ),
    )
    bpr_indices, _ = rank_factor_candidates(
        warm_user_ids,
        user_indices,
        bpr_users,
        catalog_ids,
        bpr_items,
        k=candidate_k,
        on_batch=lambda current, total: progress.update(
            total + current,
            total * 2,
            "Scoring BPR Top-K for warm test users",
        ),
    )

    candidates_by_user: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for row, user_id in enumerate(warm_user_ids):
        union_indices = np.unique(
            np.concatenate((als_indices[row], bpr_indices[row]))
        )
        user_index = int(user_indices[row])
        als_scores = als_items[union_indices] @ als_users[user_index]
        bpr_scores = bpr_items[union_indices] @ bpr_users[user_index]
        gnn_scores = gnn_items[union_indices] @ gnn_users[user_index]
        base_scores = _hybrid_scores(als_scores, bpr_scores, gnn_scores, weights)
        candidates_by_user[int(user_id)] = (
            catalog_ids[union_indices].astype(np.int64, copy=False),
            base_scores,
        )
    return candidates_by_user


def _asof_join_inventory(
    queries: list[EventQuery],
    candidates_by_user: dict[int, tuple[np.ndarray, np.ndarray]],
    prepared_inventory: pd.DataFrame,
    timestamp_column: str,
) -> pd.DataFrame:
    query_ids: list[np.ndarray] = []
    user_ids: list[np.ndarray] = []
    timestamps: list[np.ndarray] = []
    item_arrays: list[np.ndarray] = []
    score_arrays: list[np.ndarray] = []

    for query in queries:
        if not query.is_warm:
            continue
        candidate_pair = candidates_by_user.get(query.user_id)
        if candidate_pair is None:
            continue
        items, base_scores = candidate_pair
        if not len(items):
            continue
        count = len(items)
        query_ids.append(np.full(count, query.query_id, dtype=object))
        user_ids.append(np.full(count, query.user_id, dtype=np.int64))
        timestamps.append(np.full(count, query.timestamp, dtype=np.int64))
        item_arrays.append(items)
        score_arrays.append(base_scores)

    if not item_arrays:
        return pd.DataFrame(
            {
                "query_id": pd.Series(dtype="object"),
                "user_id": pd.Series(dtype="int64"),
                timestamp_column: pd.Series(dtype="int64"),
                "item_id": pd.Series(dtype="int64"),
                "base_score": pd.Series(dtype="float64"),
                "available": pd.Series(dtype="Int64"),
                "availability_status": pd.Series(dtype="object"),
                "property_timestamp": pd.Series(dtype="Int64"),
            }
        )

    candidates = pd.DataFrame(
        {
            "query_id": np.concatenate(query_ids),
            "user_id": np.concatenate(user_ids),
            timestamp_column: np.concatenate(timestamps),
            "item_id": np.concatenate(item_arrays),
            "base_score": np.concatenate(score_arrays),
        }
    )

    if prepared_inventory.empty:
        candidates["available"] = pd.Series(
            pd.NA, index=candidates.index, dtype="Int64"
        )
        candidates["availability_status"] = "unknown"
        candidates["property_timestamp"] = pd.Series(
            pd.NA, index=candidates.index, dtype="Int64"
        )
        return candidates.sort_values(
            [timestamp_column, "user_id", "query_id", "item_id"], kind="stable"
        ).reset_index(drop=True)

    candidate_items = candidates["item_id"].unique()
    relevant_inventory = prepared_inventory.loc[
        prepared_inventory["item_id"].isin(candidate_items)
    ].copy()
    if relevant_inventory.empty:
        candidates["available"] = pd.Series(
            pd.NA, index=candidates.index, dtype="Int64"
        )
        candidates["availability_status"] = "unknown"
        candidates["property_timestamp"] = pd.Series(
            pd.NA, index=candidates.index, dtype="Int64"
        )
        return candidates.sort_values(
            [timestamp_column, "user_id", "query_id", "item_id"], kind="stable"
        ).reset_index(drop=True)

    candidates_for_join = candidates.sort_values(
        [timestamp_column, "item_id", "query_id"], kind="stable"
    ).reset_index(drop=True)
    relevant_inventory = relevant_inventory.sort_values(
        ["property_timestamp", "item_id"], kind="stable"
    ).reset_index(drop=True)

    joined = pd.merge_asof(
        candidates_for_join,
        relevant_inventory,
        left_on=timestamp_column,
        right_on="property_timestamp",
        by="item_id",
        direction="backward",
        allow_exact_matches=True,
    )
    matched_mask = joined["property_timestamp"].notna()
    if matched_mask.any():
        if (
            joined.loc[matched_mask, "property_timestamp"].to_numpy(dtype=np.int64)
            > joined.loc[matched_mask, timestamp_column].to_numpy(dtype=np.int64)
        ).any():
            raise ValueError("As-of inventory join leaked future property_timestamp")

    statuses = joined["availability_status"].fillna("unknown").astype(str)
    unknown_mask = statuses == "unknown"
    available_col = pd.Series(pd.NA, index=joined.index, dtype="Int64")
    available_col.loc[statuses == "available"] = 1
    available_col.loc[statuses == "unavailable"] = 0
    property_ts_col = joined["property_timestamp"].astype("Int64")
    property_ts_col.loc[unknown_mask] = pd.NA

    joined["availability_status"] = statuses.astype(object)
    joined["available"] = available_col
    joined["property_timestamp"] = property_ts_col
    return joined.sort_values(
        [timestamp_column, "user_id", "query_id", "item_id"], kind="stable"
    ).reset_index(drop=True)


def apply_inventory_adjustment(
    base_scores: np.ndarray,
    availability_status: np.ndarray,
    *,
    inventory_enabled: bool,
    gamma: float,
) -> np.ndarray:
    """Multiply available items by gamma when enabled; keep unavailable/unknown unchanged."""
    scores = np.asarray(base_scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("base_scores contain non-finite values")
    if not inventory_enabled:
        return scores.copy()
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma must be finite and non-negative")
    statuses = np.asarray(availability_status, dtype=object)
    is_available = statuses == "available"
    return np.where(is_available, scores * float(gamma), scores)


def _query_cutoff_metrics(
    ranked_items: np.ndarray,
    relevant: frozenset[int],
    cutoffs: tuple[int, ...] = K_VALUES,
) -> dict[int, dict[str, float]]:
    count = len(ranked_items)
    if count == 0:
        return {
            cutoff: {
                "ndcg": 0.0,
                "recall": 0.0,
                "precision": 0.0,
                "hit_ratio": 0.0,
                "mrr": 0.0,
                "map": 0.0,
            }
            for cutoff in cutoffs
        }

    hits = np.fromiter(
        (int(item_id) in relevant for item_id in ranked_items),
        dtype=np.float64,
        count=count,
    )
    cum_hits = np.cumsum(hits)
    cum_dcg = np.cumsum(hits * _DISCOUNTS[:count])
    has_hit = bool(cum_hits[-1] > 0.0)
    if has_hit:
        first_hit = int(np.flatnonzero(hits)[0])
        positions = np.arange(1, count + 1, dtype=np.float64)
        cum_prec_at_hits = np.cumsum((cum_hits * hits) / positions)
    else:
        first_hit = count + 1
        cum_prec_at_hits = np.zeros(count, dtype=np.float64)

    relevant_count = len(relevant)
    metrics_by_k: dict[int, dict[str, float]] = {}
    for cutoff in cutoffs:
        limit = min(cutoff, count)
        index = limit - 1
        hit_total = float(cum_hits[index])
        ideal_dcg = float(_IDEAL_DCG_CUMSUM[min(relevant_count, cutoff)])
        ndcg = float(cum_dcg[index] / ideal_dcg) if ideal_dcg > 0.0 else 0.0
        recall = hit_total / relevant_count
        precision = hit_total / cutoff
        hit_ratio = 1.0 if hit_total > 0.0 else 0.0
        mrr = 1.0 / (first_hit + 1) if first_hit < cutoff else 0.0
        map_score = (
            float(cum_prec_at_hits[index] / min(relevant_count, cutoff))
            if has_hit
            else 0.0
        )
        metrics_by_k[cutoff] = {
            "ndcg": ndcg,
            "recall": recall,
            "precision": precision,
            "hit_ratio": hit_ratio,
            "mrr": mrr,
            "map": map_score,
        }
    return metrics_by_k


def _prepare_query_slices(
    snapshot: pd.DataFrame,
    queries: list[EventQuery],
) -> dict[str, dict[str, Any]]:
    slices: dict[str, dict[str, Any]] = {}
    if snapshot.empty:
        return slices
    snapshot_sorted = snapshot.sort_values(
        ["query_id", "item_id"], kind="stable"
    ).reset_index(drop=True)
    for query_id, group in snapshot_sorted.groupby("query_id", sort=False):
        statuses = group["availability_status"].to_numpy(dtype=object)
        slices[str(query_id)] = {
            "item_ids": group["item_id"].to_numpy(dtype=np.int64),
            "base_scores": group["base_score"].to_numpy(dtype=np.float64),
            "availability_status": statuses,
            "available": group["available"].to_numpy(),
            "property_timestamp": group["property_timestamp"].to_numpy(),
            "candidate_count": len(group),
            "available_count": int(np.sum(statuses == "available")),
            "unavailable_count": int(np.sum(statuses == "unavailable")),
            "unknown_count": int(np.sum(statuses == "unknown")),
        }
    return slices


def _evaluate_query_condition(
    queries: list[EventQuery],
    query_slices: dict[str, dict[str, Any]],
    catalog_size: int,
    *,
    inventory_enabled: bool,
    gamma: float,
    collect_recommendations: bool,
) -> tuple[
    dict[str, dict[int, dict[str, float]]],
    dict[str, dict[int, dict[str, float]]],
    list[dict[str, Any]],
    dict[str, tuple[int, int]],
]:
    per_query_metrics: dict[str, dict[int, dict[str, float]]] = {}
    recommendations: list[dict[str, Any]] = []

    all_top_items: dict[str, np.ndarray] = {}
    for query in queries:
        slice_data = query_slices.get(query.query_id)
        if slice_data is None:
            per_query_metrics[query.query_id] = {
                cutoff: {
                    "ndcg": 0.0,
                    "recall": 0.0,
                    "precision": 0.0,
                    "hit_ratio": 0.0,
                    "mrr": 0.0,
                    "map": 0.0,
                }
                for cutoff in K_VALUES
            }
            all_top_items[query.query_id] = np.empty(0, dtype=np.int64)
            continue

        item_ids = slice_data["item_ids"]
        base_scores = slice_data["base_scores"]
        statuses = slice_data["availability_status"]
        adjusted_scores = apply_inventory_adjustment(
            base_scores,
            statuses,
            inventory_enabled=inventory_enabled,
            gamma=gamma,
        )
        order = np.lexsort((item_ids, -adjusted_scores))
        top_order = order[: min(RECOMMENDATION_TOP_K, len(order))]
        top_items = item_ids[top_order]
        all_top_items[query.query_id] = top_items
        per_query_metrics[query.query_id] = _query_cutoff_metrics(
            top_items, query.relevant, K_VALUES
        )

        if collect_recommendations:
            avail_arr = slice_data["available"]
            prop_ts_arr = slice_data["property_timestamp"]
            for rank_index, pos in enumerate(top_order, start=1):
                avail_val = avail_arr[pos]
                prop_ts_val = prop_ts_arr[pos]
                recommendations.append(
                    {
                        "query_id": query.query_id,
                        "user_id": query.user_id,
                        "test_timestamp": query.timestamp,
                        "inventory_enabled": inventory_enabled,
                        "gamma": float(gamma),
                        "item_id": int(item_ids[pos]),
                        "available": (
                            pd.NA if pd.isna(avail_val) else int(avail_val)
                        ),
                        "availability_status": str(statuses[pos]),
                        "property_timestamp": (
                            pd.NA if pd.isna(prop_ts_val) else int(prop_ts_val)
                        ),
                        "base_score": float(base_scores[pos]),
                        "inventory_score": float(adjusted_scores[pos]),
                        "rank": rank_index,
                    }
                )

    scope_queries = {
        "all_users": queries,
        "warm_users": [query for query in queries if query.is_warm],
    }
    scope_counts = {
        scope: (len(group), len({query.user_id for query in group}))
        for scope, group in scope_queries.items()
    }
    aggregate: dict[str, dict[int, dict[str, float]]] = {}
    metric_keys = ("ndcg", "recall", "precision", "hit_ratio", "mrr", "map")
    for scope, group in scope_queries.items():
        aggregate[scope] = {}
        query_count = len(group)
        for cutoff in K_VALUES:
            totals = {metric: 0.0 for metric in metric_keys}
            covered_items: set[int] = set()
            for query in group:
                q_metrics = per_query_metrics[query.query_id][cutoff]
                for metric in metric_keys:
                    totals[metric] += q_metrics[metric]
                covered_items.update(map(int, all_top_items[query.query_id][:cutoff]))
            aggregate[scope][cutoff] = {
                **{
                    metric: totals[metric] / query_count if query_count else 0.0
                    for metric in metric_keys
                },
                "coverage": len(covered_items) / catalog_size if catalog_size else 0.0,
            }

    return aggregate, per_query_metrics, recommendations, scope_counts


def _load_upstream(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int,
    test_gamma: float,
) -> dict[str, Any]:
    run_dir = processed_root / run_id
    split_dir = run_dir / f"split_{split_config}"
    retrieve_dir = split_dir / "retrieve" / f"seed_{seed}"
    model_comparison_dir = split_dir / "model_comparison" / f"seed_{seed}"
    manifest_path = run_dir / "manifest.json"
    inventory_history_path = run_dir / "inventory_history.csv"
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    test_path = split_dir / "test.csv"
    retrieve_config_path = retrieve_dir / "model_config.json"
    model_comparison_config_path = model_comparison_dir / "model_config.json"

    for path in (
        manifest_path,
        inventory_history_path,
        train_path,
        validation_path,
        test_path,
        retrieve_config_path,
        model_comparison_config_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"required Inventory evaluation input not found: {path}"
            )

    manifest = _read_json(manifest_path)
    if (
        manifest.get("dataset") != "retailrocket"
        or manifest.get("run_id") != run_id
        or manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION
    ):
        raise ValueError("preprocessing manifest identity/version does not match")

    expected_inv_hash = _manifest_artifact_hash(manifest, "inventory_history.csv")
    if not expected_inv_hash or sha256_file(inventory_history_path) != expected_inv_hash:
        raise ValueError("inventory_history.csv hash differs from preprocessing manifest")

    for filename, path in (
        ("train.csv", train_path),
        ("validation.csv", validation_path),
        ("test.csv", test_path),
    ):
        expected_hash = _manifest_artifact_hash(
            manifest, f"split_{split_config}", filename
        )
        if not expected_hash or sha256_file(path) != expected_hash:
            raise ValueError(f"{filename} hash differs from preprocessing manifest")

    retrieve_config = _read_json(retrieve_config_path)
    if (
        retrieve_config.get("dataset") != "retailrocket"
        or retrieve_config.get("run_id") != run_id
        or retrieve_config.get("split_config") != split_config
        or retrieve_config.get("seed") != seed
        or retrieve_config.get("stage_version", 1) != RETRIEVE_STAGE_VERSION
    ):
        raise ValueError("Retrieve config identity/version does not match")

    retrieve_inputs = retrieve_config.get("training_inputs", {}).get("sha256", {})
    if (
        retrieve_inputs.get("preprocessing_manifest.json") != sha256_file(manifest_path)
        or retrieve_inputs.get("train.csv") != sha256_file(train_path)
        or retrieve_inputs.get("validation.csv") != sha256_file(validation_path)
    ):
        raise ValueError("Retrieve training inputs differ from preprocessing artifacts")

    retrieve_required_files = (
        "als_bpr_candidates_union.csv",
        "als_user_embeddings.csv",
        "als_item_embeddings.csv",
        "bpr_user_embeddings.csv",
        "bpr_item_embeddings.csv",
    )
    retrieve_files = {
        filename: _verify_declared_artifact(retrieve_dir, retrieve_config, filename)
        for filename in retrieve_required_files
    }
    default_union_k = int(
        retrieve_config.get("model_parameters", {}).get(
            "default_union_k", DEFAULT_CANDIDATE_K
        )
    )
    if default_union_k < 1:
        raise ValueError("Retrieve default_union_k must be at least 1")

    model_comparison_config = _read_json(model_comparison_config_path)
    if (
        model_comparison_config.get("dataset") != "retailrocket"
        or model_comparison_config.get("run_id") != run_id
        or model_comparison_config.get("split_config") != split_config
        or model_comparison_config.get("seed") != seed
        or model_comparison_config.get("stage_version", 1)
        != MODEL_COMPARISON_STAGE_VERSION
        or model_comparison_config.get("evaluation_split") != "validation"
    ):
        raise ValueError("Model comparison config identity/version does not match")

    mc_inputs = model_comparison_config.get("inputs", {})
    if (
        mc_inputs.get("train.csv") != sha256_file(train_path)
        or mc_inputs.get("validation.csv") != sha256_file(validation_path)
        or mc_inputs.get("preprocessing_manifest.json") != sha256_file(manifest_path)
        or mc_inputs.get("retrieve_model_config.json")
        != sha256_file(retrieve_config_path)
    ):
        raise ValueError("Model comparison inputs differ from upstream artifacts")
    mc_retrieve_artifacts = mc_inputs.get("retrieve_artifacts", {})
    for filename in retrieve_required_files:
        if mc_retrieve_artifacts.get(filename) != retrieve_config["artifacts"][filename]:
            raise ValueError(
                f"Model comparison retrieve artifact hash mismatch for {filename}"
            )

    selection = model_comparison_config.get("selection", {}).get(
        "shared_candidate", {}
    )
    if (
        selection.get("test_used_for_selection") is not False
        or model_comparison_config.get("selection_rule", {}).get(
            "test_used_for_selection"
        )
        is not False
    ):
        raise ValueError("Model comparison selection must not use test data")
    lightgcn_sel = selection.get("lightgcn", {})
    hybrid_sel = selection.get("hybrid", {})
    selected_loss = lightgcn_sel.get("loss")
    selected_graph_variant = lightgcn_sel.get("graph_variant")
    raw_weights = hybrid_sel.get("weights", {})
    if not isinstance(selected_loss, str) or not isinstance(selected_graph_variant, str):
        raise ValueError("Model comparison is missing selected LightGCN loss/graph")
    if not all(key in raw_weights for key in ("w_als", "w_bpr", "w_gnn")):
        raise ValueError("Model comparison is missing selected Hybrid weights")
    hybrid_weights = {
        key: float(raw_weights[key]) for key in ("w_als", "w_bpr", "w_gnn")
    }
    if (
        any(not np.isfinite(w) or w < 0.0 for w in hybrid_weights.values())
        or not np.isclose(sum(hybrid_weights.values()), 1.0)
    ):
        raise ValueError("Selected Hybrid weights must be nonnegative and sum to 1")

    rank_key = f"{selected_loss}/{selected_graph_variant}"
    rank_dir = split_dir / "rank" / selected_loss / selected_graph_variant / f"seed_{seed}"
    rank_config_path = rank_dir / "model_config.json"
    if not rank_config_path.is_file():
        raise FileNotFoundError(
            f"Selected Rank model_config.json not found: {rank_config_path}"
        )
    rank_config = _read_json(rank_config_path)
    if (
        rank_config.get("dataset") != "retailrocket"
        or rank_config.get("run_id") != run_id
        or rank_config.get("split_config") != split_config
        or rank_config.get("seed") != seed
        or rank_config.get("loss") != selected_loss
        or rank_config.get("graph_variant") != selected_graph_variant
        or rank_config.get("stage_version", 1) != RANK_STAGE_VERSION
    ):
        raise ValueError(f"Selected Rank config identity/version mismatch: {rank_config_path}")
    if rank_config.get("selection", {}).get("test_used_for_selection") is not False:
        raise ValueError("Selected Rank checkpoint selection used test data")
    rank_inputs = rank_config.get("training_inputs", {}).get("sha256", {})
    if (
        rank_inputs.get("train.csv") != sha256_file(train_path)
        or rank_inputs.get("validation.csv") != sha256_file(validation_path)
        or rank_inputs.get("preprocessing_manifest.json") != sha256_file(manifest_path)
        or rank_inputs.get("retrieve_model_config.json")
        != sha256_file(retrieve_config_path)
        or rank_inputs.get("candidate_union.csv")
        != retrieve_config["artifacts"]["als_bpr_candidates_union.csv"]
    ):
        raise ValueError("Selected Rank inputs differ from current upstream artifacts")

    rank_required_files = (
        "user_embeddings.csv",
        "item_embeddings.csv",
        "candidate_scores.csv",
    )
    rank_files = {
        filename: _verify_declared_artifact(rank_dir, rank_config, filename)
        for filename in rank_required_files
    }
    mc_rank_hashes = mc_inputs.get("rank_artifacts", {}).get(rank_key, {})
    if mc_rank_hashes.get("model_config.json") != sha256_file(rank_config_path):
        raise ValueError("Selected Rank model_config.json differs from Model comparison")
    for filename in rank_required_files:
        if mc_rank_hashes.get(filename) != rank_config["artifacts"][filename]:
            raise ValueError(
                f"Selected Rank {filename} differs from Model comparison inputs"
            )

    selected_model = {
        "source_protocol": "shared_candidate",
        "model": "Hybrid",
        "loss": selected_loss,
        "graph_variant": selected_graph_variant,
        "weights": hybrid_weights,
        "validation_ndcg_at_50": float(hybrid_sel.get("validation_ndcg_at_50", 0.0)),
    }
    input_hashes = {
        "preprocessing_manifest.json": sha256_file(manifest_path),
        "inventory_history.csv": sha256_file(inventory_history_path),
        "train.csv": sha256_file(train_path),
        "validation.csv": sha256_file(validation_path),
        "test.csv": sha256_file(test_path),
        "retrieve_model_config.json": sha256_file(retrieve_config_path),
        "model_comparison_model_config.json": sha256_file(model_comparison_config_path),
        "selected_rank_model_config.json": sha256_file(rank_config_path),
        "retrieve_artifacts": {
            filename: retrieve_config["artifacts"][filename]
            for filename in retrieve_required_files
        },
        "selected_rank_artifacts": {
            filename: rank_config["artifacts"][filename]
            for filename in rank_required_files
        },
    }

    output_dir = split_dir / "inventory" / f"seed_{seed}"
    static_expected_fields = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "split_config": split_config,
        "seed": seed,
        "phase": "inventory_eval",
        "experiment_phase": "base",
        "stage_version": INVENTORY_STAGE_VERSION,
        "evaluation_split": "test",
        "test_gamma": float(test_gamma),
        "validation_sensitivity_gammas": list(VALIDATION_GAMMAS),
        "candidate_k": default_union_k,
        "recommendation_top_k": RECOMMENDATION_TOP_K,
        "cutoffs": list(K_VALUES),
        "scopes": ["all_users", "warm_users"],
        "selected_model": selected_model,
        "inputs": input_hashes,
    }
    return {
        "run_dir": run_dir,
        "split_dir": split_dir,
        "output_dir": output_dir,
        "inventory_history_path": inventory_history_path,
        "train_path": train_path,
        "validation_path": validation_path,
        "test_path": test_path,
        "retrieve_files": retrieve_files,
        "rank_files": rank_files,
        "default_union_k": default_union_k,
        "selected_model": selected_model,
        "input_hashes": input_hashes,
        "static_expected_fields": static_expected_fields,
    }


def _metrics_rows(
    aggregate: dict[str, dict[int, dict[str, float]]],
    scope_counts: dict[str, tuple[int, int]],
    *,
    run_id: str,
    split_config: str,
    seed: int,
    loss: str,
    graph_variant: str,
    evaluation_split: str,
    inventory_enabled: bool,
    gamma: float,
    experiment_config_sha256: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope, by_cutoff in aggregate.items():
        query_count, user_count = scope_counts[scope]
        for cutoff in K_VALUES:
            values = by_cutoff[cutoff]
            rows.append(
                {
                    "dataset": "retailrocket",
                    "run_id": run_id,
                    "split_config": split_config,
                    "seed": seed,
                    "loss": loss,
                    "scope": scope,
                    "inventory_enabled": inventory_enabled,
                    "gamma": float(gamma),
                    "k": cutoff,
                    "query_count": query_count,
                    "user_count": user_count,
                    "ndcg": values["ndcg"],
                    "recall": values["recall"],
                    "precision": values["precision"],
                    "hit_ratio": values["hit_ratio"],
                    "mrr": values["mrr"],
                    "map": values["map"],
                    "coverage": values["coverage"],
                    "experiment_phase": "base",
                    "evaluation_split": evaluation_split,
                    "graph_variant": graph_variant,
                    "experiment_config_sha256": experiment_config_sha256,
                }
            )
    return rows


def run_inventory_evaluation(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int = 42,
    test_gamma: float = TEST_FIXED_GAMMA,
) -> Path:
    """Evaluate validation gamma sensitivity and test as-of inventory on/off comparison."""
    if split_config not in {"80-10-10", "70-10-20"}:
        raise ValueError("split_config must be 80-10-10 or 70-10-20")
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not np.isfinite(test_gamma) or test_gamma < 0.0:
        raise ValueError("test_gamma must be finite and non-negative")

    processed_root = Path(processed_root)
    upstream = _load_upstream(processed_root, run_id, split_config, seed, test_gamma)
    output_dir: Path = upstream["output_dir"]
    if output_dir.exists():
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage="Inventory evaluation",
            expected_fields=upstream["static_expected_fields"],
        ):
            raise RuntimeError("Inventory evaluation output unexpectedly disappeared")
        print(f"Reusing verified Inventory evaluation artifacts: {output_dir}")
        return output_dir

    progress = ProgressReporter(total_steps=7)
    started = time.perf_counter()

    selected_model = upstream["selected_model"]
    selected_loss = selected_model["loss"]
    selected_graph_variant = selected_model["graph_variant"]
    hybrid_weights = selected_model["weights"]
    default_union_k = upstream["default_union_k"]
    code_hash = sha256_code(Path(__file__).resolve().parent)

    run_config = {
        **upstream["static_expected_fields"],
        "selection_rule": {
            "source_stage": "model_comparison (shared_candidate, validation-only)",
            "test_gamma_fixed": float(test_gamma),
            "validation_sensitivity_gammas": list(VALIDATION_GAMMAS),
            "test_used_for_selection": False,
        },
        "code_sha256": code_hash,
    }
    canonical_config = json.dumps(
        run_config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    experiment_config_sha256 = hashlib.sha256(canonical_config).hexdigest()

    with progress.task("Load inventory history and split interaction tables"):
        prepared_inventory = _prepare_inventory_history(
            upstream["inventory_history_path"]
        )
        train = pd.read_csv(upstream["train_path"], usecols=["user_id"])
        warm_user_ids = set(map(int, train["user_id"].unique()))
        validation = pd.read_csv(
            upstream["validation_path"],
            usecols=["timestamp", "user_id", "item_id", "event_type"],
        )
        test = pd.read_csv(
            upstream["test_path"],
            usecols=["timestamp", "user_id", "item_id", "event_type"],
        )
        validation_queries = _build_event_queries(
            validation, warm_user_ids, "validation.csv"
        )
        test_queries = _build_event_queries(test, warm_user_ids, "test.csv")
        progress.detail(
            f"Prepared {len(prepared_inventory)} deduplicated inventory events; "
            f"{len(validation_queries)} validation queries, {len(test_queries)} test queries."
        )

    with progress.task("Load verified Retrieve and Rank embeddings"):
        retrieve_files = upstream["retrieve_files"]
        rank_files = upstream["rank_files"]
        als_user_ids, als_user_emb = _load_embeddings(
            retrieve_files["als_user_embeddings.csv"], "user_id", "factor_"
        )
        als_item_ids, als_item_emb = _load_embeddings(
            retrieve_files["als_item_embeddings.csv"], "item_id", "factor_"
        )
        bpr_user_ids, bpr_user_emb = _load_embeddings(
            retrieve_files["bpr_user_embeddings.csv"], "user_id", "factor_"
        )
        bpr_item_ids, bpr_item_emb = _load_embeddings(
            retrieve_files["bpr_item_embeddings.csv"], "item_id", "factor_"
        )
        gnn_user_ids, gnn_user_emb = _load_embeddings(
            rank_files["user_embeddings.csv"], "user_id", "embedding_"
        )
        gnn_item_ids, gnn_item_emb = _load_embeddings(
            rank_files["item_embeddings.csv"], "item_id", "embedding_"
        )
        if not np.array_equal(als_user_ids, bpr_user_ids) or not np.array_equal(
            als_user_ids, gnn_user_ids
        ):
            raise ValueError("ALS, BPR, and LightGCN user catalogs differ")
        if not np.array_equal(als_item_ids, bpr_item_ids) or not np.array_equal(
            als_item_ids, gnn_item_ids
        ):
            raise ValueError("ALS, BPR, and LightGCN item catalogs differ")
        if (
            als_user_emb.shape[1] != als_item_emb.shape[1]
            or bpr_user_emb.shape[1] != bpr_item_emb.shape[1]
            or gnn_user_emb.shape[1] != gnn_item_emb.shape[1]
        ):
            raise ValueError("User and item embedding dimensions differ")
        if not warm_user_ids.issubset(set(map(int, als_user_ids))):
            raise ValueError("Embeddings are missing train users")
        catalog_size = len(als_item_ids)

    with progress.task("Build fixed Hybrid candidates for validation and test queries"):
        val_candidates_by_user = _build_validation_user_candidates(
            retrieve_files["als_bpr_candidates_union.csv"],
            rank_files["candidate_scores.csv"],
            warm_user_ids,
            hybrid_weights,
        )
        warm_test_users = sorted(
            {query.user_id for query in test_queries if query.is_warm}
        )
        test_candidates_by_user = _build_test_user_candidates(
            warm_test_users,
            default_union_k,
            als_user_ids,
            als_item_ids,
            als_user_emb,
            als_item_emb,
            bpr_user_emb,
            bpr_item_emb,
            gnn_user_emb,
            gnn_item_emb,
            hybrid_weights,
            progress,
        )

    with progress.task("As-of join inventory history to validation and test queries"):
        val_snapshot = _asof_join_inventory(
            validation_queries,
            val_candidates_by_user,
            prepared_inventory,
            "validation_timestamp",
        )
        test_snapshot = _asof_join_inventory(
            test_queries,
            test_candidates_by_user,
            prepared_inventory,
            "test_timestamp",
        )
        progress.detail(
            f"Joined {len(val_snapshot)} validation candidate-query rows and "
            f"{len(test_snapshot)} test candidate-query rows."
        )

    with progress.task("Evaluate validation gamma sensitivity"):
        val_slices = _prepare_query_slices(val_snapshot, validation_queries)
        val_metric_rows: list[dict[str, Any]] = []
        val_conditions = [(False, 1.0)] + [
            (True, float(gamma)) for gamma in VALIDATION_GAMMAS
        ]
        for index, (enabled, gamma) in enumerate(val_conditions, start=1):
            progress.update(
                index,
                len(val_conditions),
                f"Validation gamma={gamma} (enabled={enabled})",
            )
            aggregate, _, _, scope_counts = _evaluate_query_condition(
                validation_queries,
                val_slices,
                catalog_size,
                inventory_enabled=enabled,
                gamma=gamma,
                collect_recommendations=False,
            )
            val_metric_rows.extend(
                _metrics_rows(
                    aggregate,
                    scope_counts,
                    run_id=run_id,
                    split_config=split_config,
                    seed=seed,
                    loss=selected_loss,
                    graph_variant=selected_graph_variant,
                    evaluation_split="validation",
                    inventory_enabled=enabled,
                    gamma=gamma,
                    experiment_config_sha256=experiment_config_sha256,
                )
            )

    with progress.task("Evaluate paired test inventory on/off comparison"):
        test_slices = _prepare_query_slices(test_snapshot, test_queries)
        progress.update(1, 2, "Evaluating test inventory_enabled=False (gamma=1.0)")
        off_agg, off_per_query, off_recs, scope_counts = _evaluate_query_condition(
            test_queries,
            test_slices,
            catalog_size,
            inventory_enabled=False,
            gamma=1.0,
            collect_recommendations=True,
        )
        progress.update(
            2, 2, f"Evaluating test inventory_enabled=True (gamma={test_gamma})"
        )
        on_agg, on_per_query, on_recs, _ = _evaluate_query_condition(
            test_queries,
            test_slices,
            catalog_size,
            inventory_enabled=True,
            gamma=float(test_gamma),
            collect_recommendations=True,
        )

        test_metric_rows = _metrics_rows(
            off_agg,
            scope_counts,
            run_id=run_id,
            split_config=split_config,
            seed=seed,
            loss=selected_loss,
            graph_variant=selected_graph_variant,
            evaluation_split="test",
            inventory_enabled=False,
            gamma=1.0,
            experiment_config_sha256=experiment_config_sha256,
        ) + _metrics_rows(
            on_agg,
            scope_counts,
            run_id=run_id,
            split_config=split_config,
            seed=seed,
            loss=selected_loss,
            graph_variant=selected_graph_variant,
            evaluation_split="test",
            inventory_enabled=True,
            gamma=float(test_gamma),
            experiment_config_sha256=experiment_config_sha256,
        )

        per_query_rows: list[dict[str, Any]] = []
        paired_summary_rows: list[dict[str, Any]] = []
        scope_queries = {
            "all_users": test_queries,
            "warm_users": [query for query in test_queries if query.is_warm],
        }
        for scope, group in scope_queries.items():
            query_count, user_count = scope_counts[scope]
            for cutoff in K_VALUES:
                deltas_by_metric: dict[str, list[float]] = {
                    metric: [] for metric in PAIRED_METRICS
                }
                off_by_metric: dict[str, list[float]] = {
                    metric: [] for metric in PAIRED_METRICS
                }
                on_by_metric: dict[str, list[float]] = {
                    metric: [] for metric in PAIRED_METRICS
                }
                for query in group:
                    off_q = off_per_query[query.query_id][cutoff]
                    on_q = on_per_query[query.query_id][cutoff]
                    q_slice = test_slices.get(query.query_id)
                    cand_count = q_slice["candidate_count"] if q_slice else 0
                    avail_count = q_slice["available_count"] if q_slice else 0
                    unavail_count = q_slice["unavailable_count"] if q_slice else 0
                    unk_count = q_slice["unknown_count"] if q_slice else 0
                    row_payload: dict[str, Any] = {
                        "dataset": "retailrocket",
                        "run_id": run_id,
                        "experiment_phase": "base",
                        "split_config": split_config,
                        "evaluation_split": "test",
                        "seed": seed,
                        "loss": selected_loss,
                        "graph_variant": selected_graph_variant,
                        "gamma": float(test_gamma),
                        "scope": scope,
                        "k": cutoff,
                        "query_id": query.query_id,
                        "user_id": query.user_id,
                        "test_timestamp": query.timestamp,
                        "is_warm": query.is_warm,
                        "positive_count": len(query.relevant),
                        "candidate_count": cand_count,
                        "available_candidate_count": avail_count,
                        "unavailable_candidate_count": unavail_count,
                        "unknown_candidate_count": unk_count,
                    }
                    for metric in PAIRED_METRICS:
                        off_val = off_q[metric]
                        on_val = on_q[metric]
                        delta_val = on_val - off_val
                        row_payload[f"{metric}_off"] = off_val
                        row_payload[f"{metric}_on"] = on_val
                        row_payload[f"{metric}_delta"] = delta_val
                        off_by_metric[metric].append(off_val)
                        on_by_metric[metric].append(on_val)
                        deltas_by_metric[metric].append(delta_val)
                    row_payload["experiment_config_sha256"] = experiment_config_sha256
                    per_query_rows.append(row_payload)

                for metric in PAIRED_METRICS:
                    deltas_arr = np.asarray(deltas_by_metric[metric], dtype=np.float64)
                    off_arr = np.asarray(off_by_metric[metric], dtype=np.float64)
                    on_arr = np.asarray(on_by_metric[metric], dtype=np.float64)
                    paired_summary_rows.append(
                        {
                            "dataset": "retailrocket",
                            "run_id": run_id,
                            "experiment_phase": "base",
                            "split_config": split_config,
                            "evaluation_split": "test",
                            "seed": seed,
                            "loss": selected_loss,
                            "graph_variant": selected_graph_variant,
                            "gamma": float(test_gamma),
                            "scope": scope,
                            "k": cutoff,
                            "metric": metric,
                            "off_mean": (
                                float(off_arr.mean()) if len(off_arr) else 0.0
                            ),
                            "on_mean": (
                                float(on_arr.mean()) if len(on_arr) else 0.0
                            ),
                            "delta_mean": (
                                float(deltas_arr.mean()) if len(deltas_arr) else 0.0
                            ),
                            "delta_std": (
                                float(deltas_arr.std(ddof=1))
                                if len(deltas_arr) > 1
                                else float("nan")
                            ),
                            "paired_query_count": query_count,
                            "user_count": user_count,
                            "experiment_config_sha256": experiment_config_sha256,
                        }
                    )

    with progress.task("Write inventory evaluation artifacts, hashes, and config"):
        snapshot_output = test_snapshot[list(SNAPSHOT_COLUMNS)].copy()
        snapshot_output["available"] = snapshot_output["available"].astype("Int64")
        snapshot_output["property_timestamp"] = snapshot_output[
            "property_timestamp"
        ].astype("Int64")

        recs_output = pd.DataFrame(
            off_recs + on_recs, columns=list(RECOMMENDATION_COLUMNS)
        )
        if not recs_output.empty:
            recs_output["available"] = recs_output["available"].astype("Int64")
            recs_output["property_timestamp"] = recs_output[
                "property_timestamp"
            ].astype("Int64")

        frames_to_write = (
            ("inventory_test_snapshot.csv", snapshot_output),
            (
                "inventory_query_metrics.csv",
                pd.DataFrame(test_metric_rows, columns=list(QUERY_METRIC_COLUMNS)),
            ),
            (
                "inventory_validation_sensitivity_metrics.csv",
                pd.DataFrame(val_metric_rows, columns=list(QUERY_METRIC_COLUMNS)),
            ),
            (
                "inventory_query_per_query_metrics.csv",
                pd.DataFrame(per_query_rows, columns=list(PER_QUERY_COLUMNS)),
            ),
            (
                "paired_inventory_metrics.csv",
                pd.DataFrame(paired_summary_rows, columns=list(PAIRED_SUMMARY_COLUMNS)),
            ),
            ("inventory_query_recommendations.csv", recs_output),
        )

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(
            tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
        )
        try:
            for index, (filename, frame) in enumerate(frames_to_write, start=1):
                progress.update(index, len(frames_to_write), f"Writing {filename}")
                frame.to_csv(
                    temp_dir / filename,
                    index=False,
                    lineterminator="\n",
                    float_format="%.9g",
                )

            elapsed_seconds = time.perf_counter() - started
            status_counts = (
                snapshot_output["availability_status"].value_counts().to_dict()
                if not snapshot_output.empty
                else {}
            )
            total_snapshot_rows = len(snapshot_output)
            run_config.update(
                {
                    "experiment_config_sha256": experiment_config_sha256,
                    "timing_seconds": {
                        "inventory_evaluation": elapsed_seconds,
                    },
                    "query_summary": {
                        "validation_all_queries": len(validation_queries),
                        "validation_warm_queries": sum(
                            1 for query in validation_queries if query.is_warm
                        ),
                        "test_all_queries": len(test_queries),
                        "test_warm_queries": sum(
                            1 for query in test_queries if query.is_warm
                        ),
                    },
                    "availability_summary": {
                        "test_candidate_query_rows": total_snapshot_rows,
                        "status_counts": {
                            status: int(status_counts.get(status, 0))
                            for status in ("available", "unavailable", "unknown")
                        },
                        "unknown_ratio": (
                            float(status_counts.get("unknown", 0) / total_snapshot_rows)
                            if total_snapshot_rows
                            else 0.0
                        ),
                    },
                    "artifacts": {
                        path.name: sha256_file(path)
                        for path in sorted(temp_dir.glob("*.csv"))
                    },
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            (temp_dir / "model_config.json").write_text(
                json.dumps(run_config, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            _publish_run_directory(temp_dir, output_dir, progress)
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    return output_dir
