"""Validation candidate generation and retrieval diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd


CANDIDATE_K_VALUES = (100, 250, 500, 1000)
DEFAULT_CANDIDATE_K = 500
SOURCE_CANDIDATE_K = max(CANDIDATE_K_VALUES)


def rank_factor_candidates(
    user_ids: np.ndarray,
    user_indices: np.ndarray,
    user_factors: np.ndarray,
    item_ids: np.ndarray,
    item_factors: np.ndarray,
    k: int,
    batch_size: int = 128,
    on_batch: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic per-user Top-K catalog indices and scores."""
    if k < 1:
        raise ValueError("candidate K must be at least 1")
    if batch_size < 1:
        raise ValueError("candidate scoring batch_size must be at least 1")
    if len(user_ids) != len(user_indices):
        raise ValueError("user_ids and user_indices must have equal length")
    if user_factors.ndim != 2 or item_factors.ndim != 2:
        raise ValueError("user and item factors must be two-dimensional")
    if user_factors.shape[1] != item_factors.shape[1]:
        raise ValueError("user and item factor dimensions must match")
    if len(item_ids) != len(item_factors) or len(item_ids) == 0:
        raise ValueError("item_ids must match a non-empty item factor matrix")
    if len(user_indices) and (
        user_indices.min() < 0 or user_indices.max() >= len(user_factors)
    ):
        raise ValueError("user index is outside the factor matrix")

    top_k = min(k, len(item_ids))
    ranked_indices = np.empty((len(user_ids), top_k), dtype=np.int32)
    ranked_scores = np.empty((len(user_ids), top_k), dtype=np.float32)
    total_batches = (len(user_ids) + batch_size - 1) // batch_size
    for batch_number, start in enumerate(range(0, len(user_ids), batch_size), start=1):
        end = min(start + batch_size, len(user_ids))
        scores = user_factors[user_indices[start:end]] @ item_factors.T
        if not np.isfinite(scores).all():
            raise ValueError("non-finite scores encountered while generating candidates")
        for offset, row_scores in enumerate(scores):
            if top_k == len(item_ids):
                selected = np.arange(len(item_ids), dtype=np.int64)
            else:
                partition = np.argpartition(row_scores, len(item_ids) - top_k)[
                    len(item_ids) - top_k :
                ]
                threshold = row_scores[partition].min()
                higher = np.flatnonzero(row_scores > threshold)
                tied = np.flatnonzero(row_scores == threshold)
                tied = tied[np.argsort(item_ids[tied], kind="stable")]
                selected = np.concatenate(
                    (higher, tied[: top_k - len(higher)])
                )
            order = np.lexsort((item_ids[selected], -row_scores[selected]))
            selected = selected[order]
            row = start + offset
            ranked_indices[row] = selected
            ranked_scores[row] = row_scores[selected]
        if on_batch is not None:
            on_batch(batch_number, total_batches)
    return ranked_indices, ranked_scores


def _candidate_ids(
    candidate_indices: np.ndarray,
    item_ids: np.ndarray,
    row: int,
    k: int,
) -> set[int]:
    count = min(k, candidate_indices.shape[1])
    return set(map(int, item_ids[candidate_indices[row, :count]]))


def _recall_metrics(
    candidate_sets: Mapping[int, set[int]],
    truth: Mapping[int, set[int]],
    users: Sequence[int],
) -> tuple[float, int, float, float]:
    if not users:
        return 0.0, 0, 0.0, 0.0
    recalls: list[float] = []
    hit_count = 0
    candidate_counts: list[int] = []
    for user_id in users:
        relevant = truth[user_id]
        candidates = candidate_sets.get(user_id, set())
        hits = len(candidates.intersection(relevant))
        recalls.append(hits / len(relevant))
        hit_count += hits
        candidate_counts.append(len(candidates))
    return (
        float(np.mean(recalls)),
        hit_count,
        float(np.mean(candidate_counts)),
        float(np.std(candidate_counts)),
    )


def _write_source_candidates(
    path: Path,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    candidate_indices: np.ndarray,
    candidate_scores: np.ndarray,
    chunk_users: int = 2048,
) -> None:
    first_chunk = True
    ranks = np.arange(1, candidate_indices.shape[1] + 1, dtype=np.int32)
    for start in range(0, len(user_ids), chunk_users):
        end = min(start + chunk_users, len(user_ids))
        indices = candidate_indices[start:end]
        frame = pd.DataFrame(
            {
                "user_id": np.repeat(user_ids[start:end], indices.shape[1]),
                "item_id": item_ids[indices].reshape(-1),
                "rank": np.tile(ranks, end - start),
                "score": candidate_scores[start:end].reshape(-1),
            }
        )
        frame.to_csv(
            path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
            lineterminator="\n",
            float_format="%.9g",
        )
        first_chunk = False
    if first_chunk:
        pd.DataFrame(columns=["user_id", "item_id", "rank", "score"]).to_csv(
            path, index=False, lineterminator="\n"
        )


def build_candidate_artifacts(
    output_dir: Path,
    dataset: str,
    run_id: str,
    split_config: str,
    seed: int,
    validation_truth: Mapping[int, set[int]],
    user_ids: np.ndarray,
    user_factors_by_model: Mapping[str, np.ndarray],
    item_ids: np.ndarray,
    item_factors_by_model: Mapping[str, np.ndarray],
    batch_size: int = 128,
    on_batch: Callable[[str, int, int], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Write Top-1000 source candidates, Top-500 union, coverage, and metrics."""
    if not validation_truth:
        raise ValueError("validation has no addtocart/transaction positive users")
    if set(user_factors_by_model) != {"ALS", "BPR"}:
        raise ValueError("candidate generation requires ALS and BPR factors")
    if set(item_factors_by_model) != {"ALS", "BPR"}:
        raise ValueError("candidate generation requires ALS and BPR factors")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    user_index = {int(user_id): index for index, user_id in enumerate(user_ids)}
    evaluation_users = sorted(map(int, validation_truth))
    warm_users = [user_id for user_id in evaluation_users if user_id in user_index]
    warm_user_ids = np.asarray(warm_users, dtype=np.int64)
    warm_user_indices = np.asarray(
        [user_index[user_id] for user_id in warm_users], dtype=np.int64
    )

    candidate_indices: dict[str, np.ndarray] = {}
    candidate_scores: dict[str, np.ndarray] = {}
    for model_name in ("ALS", "BPR"):
        indices, scores = rank_factor_candidates(
            warm_user_ids,
            warm_user_indices,
            user_factors_by_model[model_name],
            item_ids,
            item_factors_by_model[model_name],
            SOURCE_CANDIDATE_K,
            batch_size=batch_size,
            on_batch=(
                (lambda current, total, name=model_name: on_batch(name, current, total))
                if on_batch is not None
                else None
            ),
        )
        candidate_indices[model_name] = indices
        candidate_scores[model_name] = scores
        filename = "als_candidates.csv" if model_name == "ALS" else "bpr_candidates.csv"
        _write_source_candidates(
            output_dir / filename,
            warm_user_ids,
            item_ids,
            indices,
            scores,
        )

    warm_row = {user_id: row for row, user_id in enumerate(warm_users)}
    jaccard_records: list[dict[str, object]] = []
    metrics_records: list[dict[str, object]] = []
    coverage_records: list[dict[str, object]] = []
    union_columns = [
        "user_id",
        "item_id",
        "in_als_topk",
        "in_bpr_topk",
        "als_rank",
        "bpr_rank",
        "als_score",
        "bpr_score",
    ]
    union_path = output_dir / "als_bpr_candidates_union.csv"
    pd.DataFrame(columns=union_columns).to_csv(
        union_path, index=False, lineterminator="\n"
    )
    union_rows: list[tuple[int, int, bool, bool, int | None, int | None, float, float]] = []

    def flush_union_rows() -> None:
        if not union_rows:
            return
        pd.DataFrame.from_records(union_rows, columns=union_columns).to_csv(
            union_path,
            mode="a",
            header=False,
            index=False,
            lineterminator="\n",
            float_format="%.9g",
        )
        union_rows.clear()

    default_k = DEFAULT_CANDIDATE_K
    default_width = min(default_k, candidate_indices["ALS"].shape[1])

    for user_id in evaluation_users:
        if user_id not in warm_row:
            coverage_records.append(
                {
                    "user_id": user_id,
                    "is_warm": False,
                    "validation_positive_item_count": len(validation_truth[user_id]),
                    "als_candidate_count_at_500": 0,
                    "bpr_candidate_count_at_500": 0,
                    "union_candidate_count_at_500": 0,
                    "als_relevant_found_at_500": 0,
                    "bpr_relevant_found_at_500": 0,
                    "union_relevant_found_at_500": 0,
                    "als_recall_at_500": 0.0,
                    "bpr_recall_at_500": 0.0,
                    "union_recall_at_500": 0.0,
                    "als_only_relevant_at_500": 0,
                    "bpr_only_relevant_at_500": 0,
                }
            )
            continue

        row = warm_row[user_id]
        relevant = validation_truth[user_id]
        als_default = _candidate_ids(candidate_indices["ALS"], item_ids, row, default_k)
        bpr_default = _candidate_ids(candidate_indices["BPR"], item_ids, row, default_k)
        union_default = als_default.union(bpr_default)
        als_hits = als_default.intersection(relevant)
        bpr_hits = bpr_default.intersection(relevant)
        union_hits = union_default.intersection(relevant)
        coverage_records.append(
            {
                "user_id": user_id,
                "is_warm": True,
                "validation_positive_item_count": len(relevant),
                "als_candidate_count_at_500": len(als_default),
                "bpr_candidate_count_at_500": len(bpr_default),
                "union_candidate_count_at_500": len(union_default),
                "als_relevant_found_at_500": len(als_hits),
                "bpr_relevant_found_at_500": len(bpr_hits),
                "union_relevant_found_at_500": len(union_hits),
                "als_recall_at_500": len(als_hits) / len(relevant),
                "bpr_recall_at_500": len(bpr_hits) / len(relevant),
                "union_recall_at_500": len(union_hits) / len(relevant),
                "als_only_relevant_at_500": len(als_hits - bpr_hits),
                "bpr_only_relevant_at_500": len(bpr_hits - als_hits),
            }
        )

        als_rank = {
            int(item_index): rank
            for rank, item_index in enumerate(
                candidate_indices["ALS"][row, :default_width], start=1
            )
        }
        bpr_rank = {
            int(item_index): rank
            for rank, item_index in enumerate(
                candidate_indices["BPR"][row, :default_width], start=1
            )
        }
        ordered_union = np.asarray(
            sorted(
                als_rank.keys() | bpr_rank.keys(),
                key=lambda index: (
                    min(
                        als_rank.get(index, default_width + 1),
                        bpr_rank.get(index, default_width + 1),
                    ),
                    int(item_ids[index]),
                ),
            ),
            dtype=np.int64,
        )
        als_union_scores = (
            user_factors_by_model["ALS"][user_index[user_id]]
            @ item_factors_by_model["ALS"][ordered_union].T
        )
        bpr_union_scores = (
            user_factors_by_model["BPR"][user_index[user_id]]
            @ item_factors_by_model["BPR"][ordered_union].T
        )
        for item_position, item_index in enumerate(ordered_union):
            union_rows.append(
                (
                    user_id,
                    int(item_ids[item_index]),
                    item_index in als_rank,
                    item_index in bpr_rank,
                    als_rank.get(item_index),
                    bpr_rank.get(item_index),
                    float(als_union_scores[item_position]),
                    float(bpr_union_scores[item_position]),
                )
            )
            if len(union_rows) >= 10_000:
                flush_union_rows()

        for k in CANDIDATE_K_VALUES:
            als_set = _candidate_ids(candidate_indices["ALS"], item_ids, row, k)
            bpr_set = _candidate_ids(candidate_indices["BPR"], item_ids, row, k)
            intersection_count = len(als_set.intersection(bpr_set))
            union_count = len(als_set.union(bpr_set))
            jaccard = intersection_count / union_count if union_count else None
            jaccard_records.append(
                {
                    "user_id": user_id,
                    "k_als": k,
                    "k_bpr": k,
                    "intersection_count": intersection_count,
                    "union_count": union_count,
                    "jaccard": jaccard,
                }
            )

    flush_union_rows()

    coverage = pd.DataFrame.from_records(coverage_records)
    jaccard_frame = pd.DataFrame.from_records(
        jaccard_records,
        columns=[
            "user_id",
            "k_als",
            "k_bpr",
            "intersection_count",
            "union_count",
            "jaccard",
        ],
    )

    for k in CANDIDATE_K_VALUES:
        source_sets: dict[str, dict[int, set[int]]] = {"ALS": {}, "BPR": {}}
        for user_id in warm_users:
            row = warm_row[user_id]
            for model_name in ("ALS", "BPR"):
                source_sets[model_name][user_id] = _candidate_ids(
                    candidate_indices[model_name], item_ids, row, k
                )
        union_sets: dict[int, set[int]] = {}
        for user_id in evaluation_users:
            if user_id in warm_row:
                row = warm_row[user_id]
                union_sets[user_id] = source_sets["ALS"][user_id].union(
                    source_sets["BPR"][user_id]
                )
            else:
                union_sets[user_id] = set()

        for model_name, candidate_sets in (
            ("ALS", source_sets["ALS"]),
            ("BPR", source_sets["BPR"]),
            ("ALS+BPR_union", union_sets),
        ):
            for scope, scope_users in (
                ("all_users", evaluation_users),
                ("warm_users", warm_users),
            ):
                recall, hit_count, mean_count, std_count = _recall_metrics(
                    candidate_sets, validation_truth, scope_users
                )
                if model_name == "ALS+BPR_union":
                    intersections = [
                        len(
                            source_sets["ALS"].get(user_id, set()).intersection(
                                source_sets["BPR"].get(user_id, set())
                            )
                        )
                        for user_id in scope_users
                    ]
                    source_candidate_total = sum(
                        len(source_sets["ALS"].get(user_id, set()))
                        + len(source_sets["BPR"].get(user_id, set()))
                        for user_id in scope_users
                    )
                    als_only_relevant = sum(
                        len(
                            source_sets["ALS"].get(user_id, set())
                            .difference(source_sets["BPR"].get(user_id, set()))
                            .intersection(validation_truth[user_id])
                        )
                        for user_id in scope_users
                    )
                    bpr_only_relevant = sum(
                        len(
                            source_sets["BPR"].get(user_id, set())
                            .difference(source_sets["ALS"].get(user_id, set()))
                            .intersection(validation_truth[user_id])
                        )
                        for user_id in scope_users
                    )
                    mean_intersection = (
                        float(np.mean(intersections)) if intersections else 0.0
                    )
                    duplicate_rate = (
                        sum(intersections) / source_candidate_total
                        if source_candidate_total
                        else 0.0
                    )
                else:
                    mean_intersection = None
                    duplicate_rate = None
                    als_only_relevant = None
                    bpr_only_relevant = None
                metrics_records.append(
                    {
                        "dataset": dataset,
                        "run_id": run_id,
                        "split_config": split_config,
                        "seed": seed,
                        "metric_type": "candidate_recall",
                        "model": model_name,
                        "k_als": k,
                        "k_bpr": k,
                        "scope": scope,
                        "candidate_recall": recall,
                        "relevant_item_hit_count": hit_count,
                        "mean_candidate_count": mean_count,
                        "std_candidate_count": std_count,
                        "mean_union_count": (
                            mean_count if model_name == "ALS+BPR_union" else None
                        ),
                        "mean_intersection_count": mean_intersection,
                        "duplicate_rate": duplicate_rate,
                        "als_only_relevant_item_count": als_only_relevant,
                        "bpr_only_relevant_item_count": bpr_only_relevant,
                        "mean_jaccard": None,
                        "std_jaccard": None,
                        "pooled_jaccard": None,
                        "empty_both_user_count": None,
                    }
                )

        per_user = jaccard_frame.loc[jaccard_frame["k_als"] == k]
        nonempty = per_user.loc[per_user["union_count"] > 0, "jaccard"].astype(float)
        intersection_total = int(per_user["intersection_count"].sum())
        union_total = int(per_user["union_count"].sum())
        metrics_records.append(
            {
                "dataset": dataset,
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "metric_type": "candidate_jaccard",
                "model": "ALS_vs_BPR",
                "k_als": k,
                "k_bpr": k,
                "scope": "warm_users",
                "candidate_recall": None,
                "relevant_item_hit_count": None,
                "mean_candidate_count": None,
                "std_candidate_count": None,
                "mean_union_count": None,
                "mean_intersection_count": None,
                "duplicate_rate": None,
                "als_only_relevant_item_count": None,
                "bpr_only_relevant_item_count": None,
                "mean_jaccard": float(nonempty.mean()) if not nonempty.empty else None,
                "std_jaccard": float(nonempty.std(ddof=0)) if not nonempty.empty else None,
                "pooled_jaccard": (
                    intersection_total / union_total if union_total else None
                ),
                "empty_both_user_count": int((per_user["union_count"] == 0).sum()),
            }
        )

    metrics = pd.DataFrame.from_records(metrics_records)
    coverage.to_csv(
        output_dir / "retrieval_user_coverage.csv",
        index=False,
        lineterminator="\n",
        float_format="%.9g",
    )
    jaccard_frame.to_csv(
        output_dir / "candidate_jaccard_per_user.csv",
        index=False,
        lineterminator="\n",
        float_format="%.9g",
    )
    metrics.to_csv(
        output_dir / "retrieval_metrics.csv",
        index=False,
        lineterminator="\n",
        float_format="%.9g",
    )
    return {
        "retrieval_metrics": metrics,
        "candidate_jaccard_per_user": jaccard_frame,
        "retrieval_user_coverage": coverage,
    }


def validation_recall_at_k(
    candidate_indices: np.ndarray,
    item_ids: np.ndarray,
    validation_truth: Mapping[int, set[int]],
    warm_user_ids: np.ndarray,
    k: int,
) -> float:
    """Macro Candidate Recall, with cold validation users contributing zero."""
    if not validation_truth:
        return 0.0
    warm_row = {int(user_id): row for row, user_id in enumerate(warm_user_ids)}
    recall_sum = 0.0
    for user_id, relevant in validation_truth.items():
        row = warm_row.get(int(user_id))
        if row is None:
            continue
        predicted = _candidate_ids(candidate_indices, item_ids, row, k)
        recall_sum += len(predicted.intersection(relevant)) / len(relevant)
    return recall_sum / len(validation_truth)
