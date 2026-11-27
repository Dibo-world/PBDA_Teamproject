"""Shared ranking metrics and locked-selection final test evaluation stage."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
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
    from .candidate_analysis import (
        CANDIDATE_K_VALUES,
        DEFAULT_CANDIDATE_K,
        SOURCE_CANDIDATE_K,
        _recall_metrics,
        rank_factor_candidates,
    )
    from .category_ablation import USER_ITEM, USER_ITEM_CATEGORY, _hash_pairs
    from .inventory import (
        INVENTORY_STAGE_VERSION,
        _manifest_artifact_hash,
        _require_integer_series,
    )
    from .model_comparison import (
        MODEL_COMPARISON_STAGE_VERSION,
        _load_embeddings,
        _normalized,
        _rank_items,
        _read_json,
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
    from .rank import GRAPH_VARIANTS, LOSS_CONFIGS, RANK_STAGE_VERSION
    from .retrieve import POSITIVE_EVENTS, RETRIEVE_STAGE_VERSION
else:
    from candidate_analysis import (
        CANDIDATE_K_VALUES,
        DEFAULT_CANDIDATE_K,
        SOURCE_CANDIDATE_K,
        _recall_metrics,
        rank_factor_candidates,
    )
    from category_ablation import USER_ITEM, USER_ITEM_CATEGORY, _hash_pairs
    from inventory import (
        INVENTORY_STAGE_VERSION,
        _manifest_artifact_hash,
        _require_integer_series,
    )
    from model_comparison import (
        MODEL_COMPARISON_STAGE_VERSION,
        _load_embeddings,
        _normalized,
        _rank_items,
        _read_json,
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
    from rank import GRAPH_VARIANTS, LOSS_CONFIGS, RANK_STAGE_VERSION
    from retrieve import POSITIVE_EVENTS, RETRIEVE_STAGE_VERSION


FINAL_TEST_STAGE_VERSION = 1
K_VALUES = (5, 10, 20, *range(30, 201, 10))
MAX_K = max(K_VALUES)
PROTOCOLS = ("all_catalog", "shared_candidate")
MODEL_NAMES = ("ALS", "BPR", "LightGCN", "ALS+BPR", "Hybrid")
ALLOWED_EVENTS = {"view", "addtocart", "transaction"}
RANKING_METRICS = ("ndcg", "recall", "precision", "hit_ratio", "mrr", "map")
WIDE_METRICS = (*RANKING_METRICS, "coverage")
TIDY_METRIC_COLUMNS = (
    "dataset",
    "run_id",
    "experiment_phase",
    "split_config",
    "evaluation_split",
    "seed",
    "comparison_protocol",
    "model",
    "loss",
    "graph_variant",
    "ablation",
    "scope",
    "inventory_enabled",
    "gamma",
    "k",
    "ndcg",
    "recall",
    "precision",
    "hit_ratio",
    "mrr",
    "map",
    "coverage",
    "candidate_recall",
    "mean_candidate_count",
    "mean_union_size",
    "experiment_config_sha256",
)
TIMING_COLUMNS = (
    "stage",
    "started_at_utc",
    "finished_at_utc",
    "elapsed_seconds",
    "device",
    "seed",
    "split_config",
    "model",
    "loss",
    "ablation",
)
_DISCOUNTS = 1.0 / np.log2(np.arange(2, MAX_K + 2, dtype=np.float64))
_IDEAL_DCG_CUMSUM = np.concatenate(([0.0], np.cumsum(_DISCOUNTS)))


def compute_ranking_metrics_for_entity(
    ranked_items: np.ndarray,
    relevant: set[int] | frozenset[int],
    cutoffs: tuple[int, ...] = K_VALUES,
) -> dict[int, dict[str, float]]:
    """Compute user-level or event-query-level ranking metrics across cutoffs."""
    if not relevant:
        raise ValueError("evaluation truth must contain at least one relevant item")
    count = len(ranked_items)
    if count == 0:
        return {
            cutoff: {metric: 0.0 for metric in RANKING_METRICS}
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
        if cutoff < 1 or cutoff > MAX_K:
            raise ValueError(f"cutoff must be between 1 and {MAX_K}: {cutoff}")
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


def aggregate_entity_metrics(
    entity_metrics: Mapping[Any, Mapping[int, Mapping[str, float]]],
    top_items_by_entity: Mapping[Any, np.ndarray],
    scope_entity_ids: Sequence[Any],
    catalog_size: int,
    *,
    cutoffs: tuple[int, ...] = K_VALUES,
    candidate_recalls: Mapping[Any, float] | None = None,
) -> dict[int, dict[str, float]]:
    """Aggregate per-entity ranking metrics and catalog coverage over a scope."""
    entity_count = len(scope_entity_ids)
    aggregated: dict[int, dict[str, float]] = {}
    candidate_recall_mean = (
        float(
            np.mean([candidate_recalls[entity_id] for entity_id in scope_entity_ids])
        )
        if candidate_recalls is not None and entity_count
        else 0.0
    )
    for cutoff in cutoffs:
        totals = {metric: 0.0 for metric in RANKING_METRICS}
        covered_items: set[int] = set()
        for entity_id in scope_entity_ids:
            metrics = entity_metrics[entity_id][cutoff]
            for metric in RANKING_METRICS:
                totals[metric] += float(metrics[metric])
            covered_items.update(
                map(int, top_items_by_entity[entity_id][:cutoff])
            )
        row = {
            metric: totals[metric] / entity_count if entity_count else 0.0
            for metric in RANKING_METRICS
        }
        row["coverage"] = (
            len(covered_items) / catalog_size if catalog_size > 0 else 0.0
        )
        if candidate_recalls is not None:
            row["candidate_recall"] = candidate_recall_mean
        aggregated[cutoff] = row
    return aggregated


def _positive_test_truth(test_frame: pd.DataFrame) -> dict[int, frozenset[int]]:
    required = {"timestamp", "user_id", "item_id", "event_type"}
    missing = required.difference(test_frame.columns)
    if missing:
        raise ValueError(f"test.csv is missing columns: {sorted(missing)}")
    if test_frame.empty:
        raise ValueError("test.csv contains no interactions")
    _require_integer_series(test_frame["user_id"], "user_id", "test.csv")
    _require_integer_series(test_frame["item_id"], "item_id", "test.csv")
    event_types = test_frame["event_type"].astype(str).str.strip().str.lower()
    if not set(event_types.unique()).issubset(ALLOWED_EVENTS):
        raise ValueError("test.csv contains unsupported event types")
    positives = test_frame.loc[event_types.isin(POSITIVE_EVENTS)]
    if positives.empty:
        raise ValueError("test.csv contains no addtocart/transaction positives")
    return {
        int(user_id): frozenset(map(int, group["item_id"].unique()))
        for user_id, group in positives.groupby("user_id", sort=True)
    }


def _hash_user_item_pairs(pairs: Iterable[tuple[int, int]]) -> str:
    sorted_pairs = sorted(pairs)
    frame = pd.DataFrame(sorted_pairs, columns=["user_id", "item_id"])
    return hashlib.sha256(
        frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()


def _hash_catalog_items(catalog_ids: np.ndarray) -> str:
    frame = pd.DataFrame({"item_id": np.sort(catalog_ids.astype(np.int64))})
    return hashlib.sha256(
        frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()


def _validate_locked_selection(
    model_comparison_config: dict[str, Any],
) -> dict[str, Any]:
    selection = model_comparison_config.get("selection", {})
    if model_comparison_config.get("selection_rule", {}).get(
        "test_used_for_selection"
    ) is not False:
        raise ValueError("Model comparison selection_rule must not use test data")
    locked: dict[str, Any] = {}
    for protocol in PROTOCOLS:
        proto_sel = selection.get(protocol)
        if not isinstance(proto_sel, dict):
            raise ValueError(
                f"Model comparison selection missing protocol: {protocol}"
            )
        if proto_sel.get("test_used_for_selection") is not False:
            raise ValueError(
                f"Model comparison {protocol} selection used test data"
            )
        lightgcn_sel = proto_sel.get("lightgcn", {})
        loss_name = lightgcn_sel.get("loss")
        graph_variant = lightgcn_sel.get("graph_variant")
        if loss_name not in LOSS_CONFIGS or graph_variant not in GRAPH_VARIANTS:
            raise ValueError(
                f"Invalid locked LightGCN selection for {protocol}: "
                f"{loss_name}/{graph_variant}"
            )
        als_bpr_weights = proto_sel.get("als_bpr", {}).get("weights", {})
        hybrid_weights = proto_sel.get("hybrid", {}).get("weights", {})
        for label, weights in (
            ("als_bpr", als_bpr_weights),
            ("hybrid", hybrid_weights),
        ):
            if not all(key in weights for key in ("w_als", "w_bpr", "w_gnn")):
                raise ValueError(
                    f"Missing {label} weights for {protocol} in Model comparison"
                )
            numeric_weights = [float(weights[key]) for key in ("w_als", "w_bpr", "w_gnn")]
            if any(not np.isfinite(w) or w < 0.0 for w in numeric_weights) or not np.isclose(
                sum(numeric_weights), 1.0
            ):
                raise ValueError(
                    f"Invalid {label} weights for {protocol}: {weights}"
                )
        locked[protocol] = {
            "lightgcn": {
                "loss": loss_name,
                "graph_variant": graph_variant,
                "validation_ndcg_at_50": float(
                    lightgcn_sel.get("validation_ndcg_at_50", 0.0)
                ),
            },
            "als_bpr": {
                "weights": {
                    key: float(als_bpr_weights[key])
                    for key in ("w_als", "w_bpr", "w_gnn")
                },
                "validation_ndcg_at_50": float(
                    proto_sel.get("als_bpr", {}).get("validation_ndcg_at_50", 0.0)
                ),
            },
            "hybrid": {
                "weights": {
                    key: float(hybrid_weights[key])
                    for key in ("w_als", "w_bpr", "w_gnn")
                },
                "validation_ndcg_at_50": float(
                    proto_sel.get("hybrid", {}).get("validation_ndcg_at_50", 0.0)
                ),
            },
        }
    return locked


def _load_upstream(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int,
) -> dict[str, Any]:
    run_dir = processed_root / run_id
    split_dir = run_dir / f"split_{split_config}"
    retrieve_dir = split_dir / "retrieve" / f"seed_{seed}"
    rank_root = split_dir / "rank"
    model_comparison_dir = split_dir / "model_comparison" / f"seed_{seed}"
    inventory_dir = split_dir / "inventory" / f"seed_{seed}"

    manifest_path = run_dir / "manifest.json"
    category_path = run_dir / "category_history.csv"
    inventory_history_path = run_dir / "inventory_history.csv"
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    test_path = split_dir / "test.csv"
    retrieve_config_path = retrieve_dir / "model_config.json"
    mc_config_path = model_comparison_dir / "model_config.json"
    inv_config_path = inventory_dir / "model_config.json"

    for path in (
        manifest_path,
        category_path,
        inventory_history_path,
        train_path,
        validation_path,
        test_path,
        retrieve_config_path,
        mc_config_path,
        inv_config_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"required Final test evaluation input not found: {path}"
            )

    manifest = _read_json(manifest_path)
    if (
        manifest.get("dataset") != "retailrocket"
        or manifest.get("run_id") != run_id
        or manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION
    ):
        raise ValueError("preprocessing manifest identity/version does not match")

    manifest_hash = sha256_file(manifest_path)
    category_hash = sha256_file(category_path)
    inv_history_hash = sha256_file(inventory_history_path)
    train_hash = sha256_file(train_path)
    val_hash = sha256_file(validation_path)
    test_hash = sha256_file(test_path)

    for parts, actual_hash, label in (
        (("category_history.csv",), category_hash, "category_history.csv"),
        (("inventory_history.csv",), inv_history_hash, "inventory_history.csv"),
        ((f"split_{split_config}", "train.csv"), train_hash, "train.csv"),
        ((f"split_{split_config}", "validation.csv"), val_hash, "validation.csv"),
        ((f"split_{split_config}", "test.csv"), test_hash, "test.csv"),
    ):
        expected_hash = _manifest_artifact_hash(manifest, *parts)
        if not expected_hash or actual_hash != expected_hash:
            raise ValueError(
                f"{label} hash differs from preprocessing manifest"
            )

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
        retrieve_inputs.get("preprocessing_manifest.json") != manifest_hash
        or retrieve_inputs.get("train.csv") != train_hash
        or retrieve_inputs.get("validation.csv") != val_hash
    ):
        raise ValueError("Retrieve inputs differ from preprocessing artifacts")

    retrieve_required = (
        "als_bpr_candidates_union.csv",
        "als_user_embeddings.csv",
        "als_item_embeddings.csv",
        "bpr_user_embeddings.csv",
        "bpr_item_embeddings.csv",
    )
    retrieve_files = {
        filename: _verify_declared_artifact(retrieve_dir, retrieve_config, filename)
        for filename in retrieve_required
    }
    default_union_k = int(
        retrieve_config.get("model_parameters", {}).get(
            "default_union_k", DEFAULT_CANDIDATE_K
        )
    )
    if default_union_k < 1:
        raise ValueError("Retrieve default_union_k must be at least 1")

    retrieve_config_hash = sha256_file(retrieve_config_path)
    expected_rank_inputs = {
        "train.csv": train_hash,
        "validation.csv": val_hash,
        "category_history.csv": category_hash,
        "preprocessing_manifest.json": manifest_hash,
        "retrieve_model_config.json": retrieve_config_hash,
        "candidate_union.csv": retrieve_config["artifacts"][
            "als_bpr_candidates_union.csv"
        ],
    }

    rank_configs: dict[str, dict[str, Any]] = {}
    rank_files: dict[str, dict[str, Path]] = {}
    rank_artifact_hashes: dict[str, dict[str, str]] = {}
    rank_graph_meta: dict[str, dict[str, Any]] = {}
    rank_required = (
        "user_embeddings.csv",
        "item_embeddings.csv",
        "candidate_scores.csv",
        "edges.csv",
        "node_counts.csv",
    )

    for loss_name in LOSS_CONFIGS:
        ui_hashes_by_variant: dict[str, str] = {}
        param_by_variant: dict[str, dict[str, Any]] = {}
        for graph_variant in GRAPH_VARIANTS:
            key = f"{loss_name}/{graph_variant}"
            rank_dir = rank_root / loss_name / graph_variant / f"seed_{seed}"
            rank_config_path = rank_dir / "model_config.json"
            if not rank_config_path.is_file():
                raise FileNotFoundError(
                    f"required Rank config not found: {rank_config_path}"
                )
            rank_config = _read_json(rank_config_path)
            if (
                rank_config.get("dataset") != "retailrocket"
                or rank_config.get("run_id") != run_id
                or rank_config.get("split_config") != split_config
                or rank_config.get("seed") != seed
                or rank_config.get("loss") != loss_name
                or rank_config.get("graph_variant") != graph_variant
                or rank_config.get("stage_version", 1) != RANK_STAGE_VERSION
            ):
                raise ValueError(
                    f"Rank config identity/version mismatch: {rank_config_path}"
                )
            if rank_config.get("selection", {}).get("test_used_for_selection") is not False:
                raise ValueError(f"{key} Rank checkpoint selection used test data")
            r_inputs = rank_config.get("training_inputs", {}).get("sha256", {})
            if any(
                r_inputs.get(name) != expected_hash
                for name, expected_hash in expected_rank_inputs.items()
            ):
                raise ValueError(
                    f"{key} Rank inputs differ from current upstream artifacts"
                )
            verified_files = {
                filename: _verify_declared_artifact(rank_dir, rank_config, filename)
                for filename in rank_required
            }
            edges = pd.read_csv(verified_files["edges.csv"])
            if not {"source_node_id", "target_node_id", "edge_type"}.issubset(
                edges.columns
            ):
                raise ValueError(f"{key} edges.csv is missing required columns")
            counts = pd.read_csv(verified_files["node_counts.csv"])
            if "category_link_coverage" not in counts.columns:
                raise ValueError(
                    f"{key} node_counts.csv is missing category_link_coverage"
                )
            coverage_values = counts["category_link_coverage"].dropna().unique()
            if len(coverage_values) != 1:
                raise ValueError(
                    f"{key} node_counts.csv has inconsistent category_link_coverage"
                )
            ui_edges = edges.loc[edges["edge_type"] == "user_item"]
            ui_hash = _hash_pairs(ui_edges)
            cat_count = int((edges["edge_type"] == "item_category").sum())
            if graph_variant == USER_ITEM and cat_count != 0:
                raise ValueError(
                    f"{key} ui_only graph unexpectedly has category edges"
                )
            if graph_variant == USER_ITEM_CATEGORY and cat_count == 0:
                raise ValueError(
                    f"{key} ui_item_category graph contains no category edges"
                )
            ui_hashes_by_variant[graph_variant] = ui_hash
            parameters = rank_config.get("model_parameters", {})
            param_by_variant[graph_variant] = {
                p: parameters.get(p)
                for p in (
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
            rank_configs[key] = rank_config
            rank_files[key] = verified_files
            rank_artifact_hashes[key] = {
                "model_config.json": sha256_file(rank_config_path),
                "user_embeddings.csv": rank_config["artifacts"]["user_embeddings.csv"],
                "item_embeddings.csv": rank_config["artifacts"]["item_embeddings.csv"],
                "candidate_scores.csv": rank_config["artifacts"]["candidate_scores.csv"],
            }
            rank_graph_meta[key] = {
                "user_item_edge_hash": ui_hash,
                "category_link_coverage": float(coverage_values[0]),
                "item_category_edge_count": cat_count,
            }

        if (
            ui_hashes_by_variant[USER_ITEM]
            != ui_hashes_by_variant[USER_ITEM_CATEGORY]
        ):
            raise ValueError(
                f"{loss_name} graph variants have different user-item edges"
            )
        if param_by_variant[USER_ITEM] != param_by_variant[USER_ITEM_CATEGORY]:
            raise ValueError(
                f"{loss_name} graph variants have mismatched hyperparameters"
            )

    mc_config = _read_json(mc_config_path)
    if (
        mc_config.get("dataset") != "retailrocket"
        or mc_config.get("run_id") != run_id
        or mc_config.get("split_config") != split_config
        or mc_config.get("seed") != seed
        or mc_config.get("stage_version", 1) != MODEL_COMPARISON_STAGE_VERSION
        or mc_config.get("evaluation_split") != "validation"
    ):
        raise ValueError("Model comparison config identity/version does not match")
    mc_inputs = mc_config.get("inputs", {})
    if (
        mc_inputs.get("train.csv") != train_hash
        or mc_inputs.get("validation.csv") != val_hash
        or mc_inputs.get("preprocessing_manifest.json") != manifest_hash
        or mc_inputs.get("category_history.csv") != category_hash
        or mc_inputs.get("retrieve_model_config.json") != retrieve_config_hash
    ):
        raise ValueError("Model comparison inputs differ from upstream artifacts")
    mc_ret_artifacts = mc_inputs.get("retrieve_artifacts", {})
    for filename in retrieve_required:
        if mc_ret_artifacts.get(filename) != retrieve_config["artifacts"][filename]:
            raise ValueError(
                f"Model comparison Retrieve hash mismatch for {filename}"
            )
    mc_rank_artifacts = mc_inputs.get("rank_artifacts", {})
    for key, expected_dict in rank_artifact_hashes.items():
        if mc_rank_artifacts.get(key) != expected_dict:
            raise ValueError(
                f"Model comparison Rank hash mismatch for {key}"
            )
    locked_selection = _validate_locked_selection(mc_config)

    inv_config = _read_json(inv_config_path)
    if (
        inv_config.get("dataset") != "retailrocket"
        or inv_config.get("run_id") != run_id
        or inv_config.get("split_config") != split_config
        or inv_config.get("seed") != seed
        or inv_config.get("stage_version", 1) != INVENTORY_STAGE_VERSION
        or inv_config.get("evaluation_split") != "test"
    ):
        raise ValueError("Inventory evaluation config identity/version does not match")
    if (
        inv_config.get("selection_rule", {}).get("test_used_for_selection")
        is not False
    ):
        raise ValueError("Inventory evaluation selection_rule used test data")
    inv_inputs = inv_config.get("inputs", {})
    if (
        inv_inputs.get("preprocessing_manifest.json") != manifest_hash
        or inv_inputs.get("inventory_history.csv") != inv_history_hash
        or inv_inputs.get("train.csv") != train_hash
        or inv_inputs.get("validation.csv") != val_hash
        or inv_inputs.get("test.csv") != test_hash
        or inv_inputs.get("retrieve_model_config.json") != retrieve_config_hash
        or inv_inputs.get("model_comparison_model_config.json")
        != sha256_file(mc_config_path)
    ):
        raise ValueError("Inventory evaluation inputs differ from upstream artifacts")
    for filename in ("inventory_query_metrics.csv", "paired_inventory_metrics.csv"):
        _verify_declared_artifact(inventory_dir, inv_config, filename)

    input_hashes = {
        "preprocessing_manifest.json": manifest_hash,
        "category_history.csv": category_hash,
        "inventory_history.csv": inv_history_hash,
        "train.csv": train_hash,
        "validation.csv": val_hash,
        "test.csv": test_hash,
        "retrieve_model_config.json": retrieve_config_hash,
        "model_comparison_model_config.json": sha256_file(mc_config_path),
        "inventory_model_config.json": sha256_file(inv_config_path),
        "retrieve_artifacts": {
            filename: retrieve_config["artifacts"][filename]
            for filename in retrieve_required
        },
        "rank_artifacts": rank_artifact_hashes,
        "inventory_artifacts": {
            "inventory_query_metrics.csv": inv_config["artifacts"][
                "inventory_query_metrics.csv"
            ],
            "paired_inventory_metrics.csv": inv_config["artifacts"][
                "paired_inventory_metrics.csv"
            ],
        },
    }

    output_dir = split_dir / "final_test" / f"seed_{seed}"
    static_expected_fields = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "split_config": split_config,
        "seed": seed,
        "phase": "final_test",
        "experiment_phase": "base",
        "stage_version": FINAL_TEST_STAGE_VERSION,
        "evaluation_split": "test",
        "protocols": list(PROTOCOLS),
        "models": list(MODEL_NAMES),
        "cutoffs": list(K_VALUES),
        "scopes": ["all_users", "warm_users"],
        "candidate_k": default_union_k,
        "locked_selection": locked_selection,
        "inputs": input_hashes,
    }
    return {
        "output_dir": output_dir,
        "train_path": train_path,
        "test_path": test_path,
        "retrieve_config": retrieve_config,
        "retrieve_files": retrieve_files,
        "rank_configs": rank_configs,
        "rank_files": rank_files,
        "rank_graph_meta": rank_graph_meta,
        "mc_config": mc_config,
        "inv_config": inv_config,
        "default_union_k": default_union_k,
        "locked_selection": locked_selection,
        "static_expected_fields": static_expected_fields,
    }


def _evaluate_model_rankings(
    rankings: Mapping[int, np.ndarray],
    truth: Mapping[int, frozenset[int]],
    scopes: Mapping[str, list[int]],
    catalog_size: int,
    candidate_counts: Mapping[int, int],
    union_sizes: Mapping[int, int],
    candidate_recalls: Mapping[int, float],
    *,
    run_id: str,
    split_config: str,
    seed: int,
    protocol: str,
    model_name: str,
    loss_name: str,
    graph_variant: str,
    ablation: str,
    experiment_config_sha256: str,
    collect_per_user: bool = False,
    warm_user_ids: set[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, dict[int, dict[str, float]]]]:
    per_entity = {
        user_id: compute_ranking_metrics_for_entity(rankings[user_id], truth[user_id])
        for user_id in scopes["all_users"]
    }
    tidy_rows: list[dict[str, Any]] = []
    per_user_rows: list[dict[str, Any]] = []
    for scope, scope_users in scopes.items():
        agg = aggregate_entity_metrics(
            per_entity,
            rankings,
            scope_users,
            catalog_size,
            cutoffs=K_VALUES,
            candidate_recalls=candidate_recalls,
        )
        mean_cand = (
            float(np.mean([candidate_counts[u] for u in scope_users]))
            if scope_users
            else 0.0
        )
        mean_union = (
            float(np.mean([union_sizes[u] for u in scope_users]))
            if scope_users
            else 0.0
        )
        for cutoff in K_VALUES:
            vals = agg[cutoff]
            tidy_rows.append(
                {
                    "dataset": "retailrocket",
                    "run_id": run_id,
                    "experiment_phase": "base",
                    "split_config": split_config,
                    "evaluation_split": "test",
                    "seed": seed,
                    "comparison_protocol": protocol,
                    "model": model_name,
                    "loss": loss_name,
                    "graph_variant": graph_variant,
                    "ablation": ablation,
                    "scope": scope,
                    "inventory_enabled": False,
                    "gamma": 1.0,
                    "k": cutoff,
                    "ndcg": vals["ndcg"],
                    "recall": vals["recall"],
                    "precision": vals["precision"],
                    "hit_ratio": vals["hit_ratio"],
                    "mrr": vals["mrr"],
                    "map": vals["map"],
                    "coverage": vals["coverage"],
                    "candidate_recall": vals["candidate_recall"],
                    "mean_candidate_count": mean_cand,
                    "mean_union_size": mean_union,
                    "experiment_config_sha256": experiment_config_sha256,
                }
            )
        if collect_per_user and warm_user_ids is not None:
            for user_id in scope_users:
                m50 = per_entity[user_id][50]
                cov50 = (
                    len(set(map(int, rankings[user_id][:50]))) / catalog_size
                    if catalog_size > 0
                    else 0.0
                )
                per_user_rows.append(
                    {
                        "dataset": "retailrocket",
                        "run_id": run_id,
                        "experiment_phase": "base",
                        "split_config": split_config,
                        "evaluation_split": "test",
                        "seed": seed,
                        "comparison_protocol": protocol,
                        "model": model_name,
                        "loss": loss_name,
                        "graph_variant": graph_variant,
                        "ablation": ablation,
                        "scope": scope,
                        "inventory_enabled": False,
                        "gamma": 1.0,
                        "k": 50,
                        "user_id": user_id,
                        "is_warm": user_id in warm_user_ids,
                        "positive_count": len(truth[user_id]),
                        "candidate_count": candidate_counts[user_id],
                        "ndcg": m50["ndcg"],
                        "recall": m50["recall"],
                        "precision": m50["precision"],
                        "hit_ratio": m50["hit_ratio"],
                        "mrr": m50["mrr"],
                        "map": m50["map"],
                        "coverage": cov50,
                        "candidate_recall": candidate_recalls[user_id],
                        "experiment_config_sha256": experiment_config_sha256,
                    }
                )
    return tidy_rows, per_user_rows, per_entity


def _build_wide_metrics(tidy_rows: list[dict[str, Any]]) -> pd.DataFrame:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in tidy_rows:
        key = (row["comparison_protocol"], row["model"], row["scope"])
        grouped.setdefault(key, []).append(row)

    wide_rows: list[dict[str, Any]] = []
    for (protocol, model_name, scope), rows in grouped.items():
        first = rows[0]
        record: dict[str, Any] = {
            "dataset": first["dataset"],
            "run_id": first["run_id"],
            "experiment_phase": first["experiment_phase"],
            "split_config": first["split_config"],
            "evaluation_split": first["evaluation_split"],
            "seed": first["seed"],
            "comparison_protocol": protocol,
            "model": model_name,
            "loss": first["loss"],
            "graph_variant": first["graph_variant"],
            "scope": scope,
            "inventory_enabled": first["inventory_enabled"],
            "gamma": first["gamma"],
            "candidate_recall": first["candidate_recall"],
            "mean_candidate_count": first["mean_candidate_count"],
            "mean_union_size": first["mean_union_size"],
            "experiment_config_sha256": first["experiment_config_sha256"],
        }
        by_k = {row["k"]: row for row in rows}
        for cutoff in K_VALUES:
            k_row = by_k[cutoff]
            for metric in WIDE_METRICS:
                record[f"{metric}_at_{cutoff}"] = k_row[metric]
        wide_rows.append(record)
    return pd.DataFrame(wide_rows)


def _compute_test_retrieval_diagnostics(
    *,
    run_id: str,
    split_config: str,
    seed: int,
    evaluation_users: list[int],
    warm_users: list[int],
    truth: Mapping[int, frozenset[int]],
    user_catalog: np.ndarray,
    catalog_ids: np.ndarray,
    als_user_emb: np.ndarray,
    als_item_emb: np.ndarray,
    bpr_user_emb: np.ndarray,
    bpr_item_emb: np.ndarray,
    default_union_k: int,
    progress: ProgressReporter,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[int, dict[str, np.ndarray]],
]:
    warm_user_ids = np.asarray(warm_users, dtype=np.int64)
    warm_user_indices = np.searchsorted(user_catalog, warm_user_ids)
    if (warm_user_indices >= len(user_catalog)).any() or not np.array_equal(
        user_catalog[warm_user_indices], warm_user_ids
    ):
        raise ValueError("Warm test users are missing from Retrieve embeddings")

    als_indices, _ = rank_factor_candidates(
        warm_user_ids,
        warm_user_indices,
        als_user_emb,
        catalog_ids,
        als_item_emb,
        k=SOURCE_CANDIDATE_K,
        on_batch=lambda cur, tot: progress.update(
            cur, tot * 2, "Scoring ALS test candidates"
        ),
    )
    bpr_indices, _ = rank_factor_candidates(
        warm_user_ids,
        warm_user_indices,
        bpr_user_emb,
        catalog_ids,
        bpr_item_emb,
        k=SOURCE_CANDIDATE_K,
        on_batch=lambda cur, tot: progress.update(
            tot + cur, tot * 2, "Scoring BPR test candidates"
        ),
    )

    warm_row = {user_id: row for row, user_id in enumerate(warm_users)}
    jaccard_records: list[dict[str, Any]] = []
    coverage_records: list[dict[str, Any]] = []
    comparison_records: list[dict[str, Any]] = []
    warm_sets: dict[int, dict[str, np.ndarray]] = {}

    default_width = min(default_union_k, als_indices.shape[1])
    for user_id in evaluation_users:
        if user_id not in warm_row:
            coverage_records.append(
                {
                    "user_id": user_id,
                    "is_warm": False,
                    "test_positive_item_count": len(truth[user_id]),
                    f"als_candidate_count_at_{default_union_k}": 0,
                    f"bpr_candidate_count_at_{default_union_k}": 0,
                    f"union_candidate_count_at_{default_union_k}": 0,
                    f"als_relevant_found_at_{default_union_k}": 0,
                    f"bpr_relevant_found_at_{default_union_k}": 0,
                    f"union_relevant_found_at_{default_union_k}": 0,
                    f"als_recall_at_{default_union_k}": 0.0,
                    f"bpr_recall_at_{default_union_k}": 0.0,
                    f"union_recall_at_{default_union_k}": 0.0,
                }
            )
            continue

        row = warm_row[user_id]
        relevant = truth[user_id]
        als_def_idx = np.sort(als_indices[row, :default_width])
        bpr_def_idx = np.sort(bpr_indices[row, :default_width])
        union_def_idx = np.unique(np.concatenate((als_def_idx, bpr_def_idx)))
        warm_sets[user_id] = {
            "als_indices": als_def_idx,
            "bpr_indices": bpr_def_idx,
            "union_indices": union_def_idx,
        }

        als_def = set(map(int, catalog_ids[als_def_idx]))
        bpr_def = set(map(int, catalog_ids[bpr_def_idx]))
        union_def = als_def.union(bpr_def)
        coverage_records.append(
            {
                "user_id": user_id,
                "is_warm": True,
                "test_positive_item_count": len(relevant),
                f"als_candidate_count_at_{default_union_k}": len(als_def),
                f"bpr_candidate_count_at_{default_union_k}": len(bpr_def),
                f"union_candidate_count_at_{default_union_k}": len(union_def),
                f"als_relevant_found_at_{default_union_k}": len(
                    als_def.intersection(relevant)
                ),
                f"bpr_relevant_found_at_{default_union_k}": len(
                    bpr_def.intersection(relevant)
                ),
                f"union_relevant_found_at_{default_union_k}": len(
                    union_def.intersection(relevant)
                ),
                f"als_recall_at_{default_union_k}": len(
                    als_def.intersection(relevant)
                )
                / len(relevant),
                f"bpr_recall_at_{default_union_k}": len(
                    bpr_def.intersection(relevant)
                )
                / len(relevant),
                f"union_recall_at_{default_union_k}": len(
                    union_def.intersection(relevant)
                )
                / len(relevant),
            }
        )

        for k in CANDIDATE_K_VALUES:
            width = min(k, als_indices.shape[1])
            als_set = set(map(int, catalog_ids[als_indices[row, :width]]))
            bpr_set = set(map(int, catalog_ids[bpr_indices[row, :width]]))
            inter_cnt = len(als_set.intersection(bpr_set))
            union_cnt = len(als_set.union(bpr_set))
            jaccard_records.append(
                {
                    "user_id": user_id,
                    "k_als": k,
                    "k_bpr": k,
                    "intersection_count": inter_cnt,
                    "union_count": union_cnt,
                    "jaccard": inter_cnt / union_cnt if union_cnt else None,
                }
            )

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
        width = min(k, als_indices.shape[1])
        source_sets: dict[str, dict[int, set[int]]] = {"ALS": {}, "BPR": {}}
        for user_id in warm_users:
            row = warm_row[user_id]
            source_sets["ALS"][user_id] = set(
                map(int, catalog_ids[als_indices[row, :width]])
            )
            source_sets["BPR"][user_id] = set(
                map(int, catalog_ids[bpr_indices[row, :width]])
            )
        union_sets = {
            user_id: (
                source_sets["ALS"][user_id].union(source_sets["BPR"][user_id])
                if user_id in warm_row
                else set()
            )
            for user_id in evaluation_users
        }
        for model_name, c_sets in (
            ("ALS", source_sets["ALS"]),
            ("BPR", source_sets["BPR"]),
            ("ALS+BPR_union", union_sets),
        ):
            for scope, scope_users in (
                ("all_users", evaluation_users),
                ("warm_users", warm_users),
            ):
                recall, hit_count, mean_count, std_count = _recall_metrics(
                    c_sets, truth, scope_users
                )
                if model_name == "ALS+BPR_union":
                    intersections = [
                        len(
                            source_sets["ALS"].get(u, set()).intersection(
                                source_sets["BPR"].get(u, set())
                            )
                        )
                        for u in scope_users
                    ]
                    source_total = sum(
                        len(source_sets["ALS"].get(u, set()))
                        + len(source_sets["BPR"].get(u, set()))
                        for u in scope_users
                    )
                    als_only = sum(
                        len(
                            source_sets["ALS"]
                            .get(u, set())
                            .difference(source_sets["BPR"].get(u, set()))
                            .intersection(truth[u])
                        )
                        for u in scope_users
                    )
                    bpr_only = sum(
                        len(
                            source_sets["BPR"]
                            .get(u, set())
                            .difference(source_sets["ALS"].get(u, set()))
                            .intersection(truth[u])
                        )
                        for u in scope_users
                    )
                    mean_inter = float(np.mean(intersections)) if intersections else 0.0
                    dup_rate = (
                        sum(intersections) / source_total if source_total else 0.0
                    )
                else:
                    mean_inter = None
                    dup_rate = None
                    als_only = None
                    bpr_only = None
                comparison_records.append(
                    {
                        "dataset": "retailrocket",
                        "run_id": run_id,
                        "split_config": split_config,
                        "evaluation_split": "test",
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
                        "mean_intersection_count": mean_inter,
                        "duplicate_rate": dup_rate,
                        "als_only_relevant_item_count": als_only,
                        "bpr_only_relevant_item_count": bpr_only,
                        "mean_jaccard": None,
                        "std_jaccard": None,
                        "pooled_jaccard": None,
                        "empty_both_user_count": None,
                    }
                )
        per_user_j = jaccard_frame.loc[jaccard_frame["k_als"] == k]
        nonempty = per_user_j.loc[per_user_j["union_count"] > 0, "jaccard"].astype(
            float
        )
        inter_tot = int(per_user_j["intersection_count"].sum())
        union_tot = int(per_user_j["union_count"].sum())
        comparison_records.append(
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "evaluation_split": "test",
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
                "std_jaccard": float(nonempty.std(ddof=0))
                if not nonempty.empty
                else None,
                "pooled_jaccard": inter_tot / union_tot if union_tot else None,
                "empty_both_user_count": int((per_user_j["union_count"] == 0).sum()),
            }
        )

    return (
        pd.DataFrame.from_records(comparison_records),
        jaccard_frame,
        pd.DataFrame.from_records(coverage_records),
        warm_sets,
    )


def _assemble_timing_rows(
    *,
    split_config: str,
    seed: int,
    retrieve_config: dict[str, Any],
    rank_configs: dict[str, dict[str, Any]],
    mc_config: dict[str, Any],
    inv_config: dict[str, Any],
    eval_started_utc: str,
    eval_finished_utc: str,
    eval_elapsed: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    ret_ts = str(retrieve_config.get("created_at_utc", ""))
    ret_dev = str(retrieve_config.get("environment", {}).get("device", "cpu"))
    ret_timings = retrieve_config.get("timing_seconds", {})
    rows.append(
        {
            "stage": "train_als",
            "started_at_utc": "",
            "finished_at_utc": ret_ts,
            "elapsed_seconds": float(
                ret_timings.get("als_fit_and_checkpoint_selection", 0.0)
            ),
            "device": "cpu",
            "seed": seed,
            "split_config": split_config,
            "model": "ALS",
            "loss": "",
            "ablation": "",
        }
    )
    rows.append(
        {
            "stage": "train_bpr",
            "started_at_utc": "",
            "finished_at_utc": ret_ts,
            "elapsed_seconds": float(
                ret_timings.get("bpr_fit_and_early_stopping", 0.0)
            ),
            "device": ret_dev,
            "seed": seed,
            "split_config": split_config,
            "model": "BPR",
            "loss": "",
            "ablation": "",
        }
    )
    rows.append(
        {
            "stage": "retrieve",
            "started_at_utc": "",
            "finished_at_utc": ret_ts,
            "elapsed_seconds": float(
                ret_timings.get("validation_candidate_analysis_and_csv", 0.0)
            ),
            "device": "cpu",
            "seed": seed,
            "split_config": split_config,
            "model": "ALS+BPR",
            "loss": "",
            "ablation": "",
        }
    )
    for loss_name in LOSS_CONFIGS:
        for graph_variant in GRAPH_VARIANTS:
            key = f"{loss_name}/{graph_variant}"
            rc = rank_configs[key]
            rc_timings = rc.get("timing_seconds", {})
            rows.append(
                {
                    "stage": "train_gnn",
                    "started_at_utc": "",
                    "finished_at_utc": str(rc.get("created_at_utc", "")),
                    "elapsed_seconds": float(
                        sum(float(v) for v in rc_timings.values())
                    ),
                    "device": str(rc.get("environment", {}).get("device", "cpu")),
                    "seed": seed,
                    "split_config": split_config,
                    "model": "LightGCN",
                    "loss": loss_name,
                    "ablation": graph_variant,
                }
            )
    mc_timings = mc_config.get("timing_seconds", {})
    rows.append(
        {
            "stage": "rank",
            "started_at_utc": "",
            "finished_at_utc": str(mc_config.get("created_at_utc", "")),
            "elapsed_seconds": float(
                mc_timings.get("evaluation_and_selection", 0.0)
            ),
            "device": "cpu",
            "seed": seed,
            "split_config": split_config,
            "model": "all_5_models",
            "loss": "",
            "ablation": "validation_model_comparison",
        }
    )
    inv_timings = inv_config.get("timing_seconds", {})
    inv_sel = inv_config.get("selected_model", {})
    rows.append(
        {
            "stage": "inventory",
            "started_at_utc": "",
            "finished_at_utc": str(inv_config.get("created_at_utc", "")),
            "elapsed_seconds": float(inv_timings.get("inventory_evaluation", 0.0)),
            "device": "cpu",
            "seed": seed,
            "split_config": split_config,
            "model": str(inv_sel.get("model", "Hybrid")),
            "loss": str(inv_sel.get("loss", "")),
            "ablation": "inventory_on_off",
        }
    )
    rows.append(
        {
            "stage": "evaluate",
            "started_at_utc": eval_started_utc,
            "finished_at_utc": eval_finished_utc,
            "elapsed_seconds": float(eval_elapsed),
            "device": "cpu",
            "seed": seed,
            "split_config": split_config,
            "model": "all_5_models",
            "loss": "",
            "ablation": "final_test",
        }
    )
    return pd.DataFrame(rows, columns=list(TIMING_COLUMNS))


def run_final_test_evaluation(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int = 42,
) -> Path:
    """Evaluate locked validation-selected models and ablations once on test.csv."""
    if split_config not in {"80-10-10", "70-10-20"}:
        raise ValueError("split_config must be 80-10-10 or 70-10-20")
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    processed_root = Path(processed_root)
    upstream = _load_upstream(processed_root, run_id, split_config, seed)
    output_dir: Path = upstream["output_dir"]
    if output_dir.exists():
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage="Final test evaluation",
            expected_fields=upstream["static_expected_fields"],
        ):
            raise RuntimeError("Final test evaluation output unexpectedly disappeared")
        print(f"Reusing verified Final test evaluation artifacts: {output_dir}")
        return output_dir

    progress = ProgressReporter(total_steps=7)
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    code_hash = sha256_code(Path(__file__).resolve().parent)

    run_config = {
        **upstream["static_expected_fields"],
        "evaluation_protocols": {
            "user_level": {
                "metrics_file": "experiment_metrics.csv",
                "protocols": list(PROTOCOLS),
                "inventory_enabled": False,
            },
            "event_query_level": {
                "source_stage": "inventory_eval",
                "metrics_file": "inventory_query_metrics.csv",
                "paired_metrics_file": "paired_inventory_metrics.csv",
                "mixed_with_user_level": False,
            },
        },
        "selection_rule": {
            "source_stage": "model_comparison (validation-only)",
            "test_used_for_selection": False,
            "test_executed_once_with_locked_selection": True,
        },
        "code_sha256": code_hash,
    }
    canonical_config = json.dumps(
        run_config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    experiment_config_sha256 = hashlib.sha256(canonical_config).hexdigest()

    with progress.task("Load train and test interactions"):
        train = pd.read_csv(upstream["train_path"], usecols=["user_id"])
        warm_user_ids = set(map(int, train["user_id"].unique()))
        test = pd.read_csv(
            upstream["test_path"],
            usecols=["timestamp", "user_id", "item_id", "event_type"],
        )
        truth = _positive_test_truth(test)
        evaluation_users = sorted(truth)
        warm_users = [u for u in evaluation_users if u in warm_user_ids]
        if not warm_users:
            raise ValueError("test.csv contains no positive warm users")
        scopes = {
            "all_users": evaluation_users,
            "warm_users": warm_users,
        }
        progress.detail(
            f"Loaded {len(evaluation_users)} positive test users "
            f"({len(warm_users)} warm, {len(evaluation_users) - len(warm_users)} cold)."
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
        if not np.array_equal(als_user_ids, bpr_user_ids):
            raise ValueError("ALS and BPR user catalogs differ")
        if not np.array_equal(als_item_ids, bpr_item_ids):
            raise ValueError("ALS and BPR item catalogs differ")
        if not warm_user_ids.issubset(set(map(int, als_user_ids))):
            raise ValueError("Retrieve embeddings are missing train users")

        rank_embeddings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for key, files in rank_files.items():
            g_users, g_user_emb = _load_embeddings(
                files["user_embeddings.csv"], "user_id", "embedding_"
            )
            g_items, g_item_emb = _load_embeddings(
                files["item_embeddings.csv"], "item_id", "embedding_"
            )
            if not np.array_equal(g_users, als_user_ids):
                raise ValueError(f"{key} user catalog differs from Retrieve")
            if not np.array_equal(g_items, als_item_ids):
                raise ValueError(f"{key} item catalog differs from Retrieve")
            if g_user_emb.shape[1] != g_item_emb.shape[1]:
                raise ValueError(f"{key} embedding dimensions differ")
            rank_embeddings[key] = (g_user_emb, g_item_emb)

        user_catalog = als_user_ids
        catalog_ids = als_item_ids
        catalog_size = len(catalog_ids)
        catalog_hash = _hash_catalog_items(catalog_ids)

    with progress.task("Compute test retrieval diagnostics and candidate sets"):
        (
            candidate_comparison_df,
            jaccard_df,
            coverage_df,
            warm_candidate_sets,
        ) = _compute_test_retrieval_diagnostics(
            run_id=run_id,
            split_config=split_config,
            seed=seed,
            evaluation_users=evaluation_users,
            warm_users=warm_users,
            truth=truth,
            user_catalog=user_catalog,
            catalog_ids=catalog_ids,
            als_user_emb=als_user_emb,
            als_item_emb=als_item_emb,
            bpr_user_emb=bpr_user_emb,
            bpr_item_emb=bpr_item_emb,
            default_union_k=upstream["default_union_k"],
            progress=progress,
        )
        union_pair_hash = _hash_user_item_pairs(
            (user_id, int(catalog_ids[item_idx]))
            for user_id, sets_dict in warm_candidate_sets.items()
            for item_idx in sets_dict["union_indices"]
        )

    with progress.task("Score warm test users and evaluate five-model protocols"):
        locked = upstream["locked_selection"]
        all_cat_sel = locked["all_catalog"]
        shared_sel = locked["shared_candidate"]
        all_cat_gnn_key = (
            f"{all_cat_sel['lightgcn']['loss']}/"
            f"{all_cat_sel['lightgcn']['graph_variant']}"
        )
        shared_gnn_key = (
            f"{shared_sel['lightgcn']['loss']}/"
            f"{shared_sel['lightgcn']['graph_variant']}"
        )

        # Score dictionaries keyed appropriately
        user_index_lookup = {
            int(u): int(idx)
            for u, idx in zip(
                warm_users,
                np.searchsorted(user_catalog, np.asarray(warm_users, dtype=np.int64)),
            )
        }
        empty_arr = np.empty(0, dtype=np.int64)
        all_cat_rankings: dict[str, dict[int, np.ndarray]] = {
            model: {u: empty_arr for u in evaluation_users} for model in MODEL_NAMES
        }
        shared_rankings: dict[str, dict[int, np.ndarray]] = {
            model: {u: empty_arr for u in evaluation_users} for model in MODEL_NAMES
        }
        gnn_all_cat_rankings: dict[str, dict[int, np.ndarray]] = {
            key: {u: empty_arr for u in evaluation_users} for key in rank_embeddings
        }
        gnn_shared_rankings: dict[str, dict[int, np.ndarray]] = {
            key: {u: empty_arr for u in evaluation_users} for key in rank_embeddings
        }
        fusion_rankings: dict[str, dict[int, np.ndarray]] = {
            name: {u: empty_arr for u in evaluation_users}
            for name in (
                "lightgcn_only",
                "als_bpr_selected",
                "hybrid_equal_weight",
                "hybrid_selected",
            )
        }
        source_ablation_rankings: dict[str, dict[int, np.ndarray]] = {
            name: {u: empty_arr for u in evaluation_users}
            for name in (
                "candidate_source_als_only",
                "candidate_source_bpr_only",
                "candidate_source_union",
            )
        }

        catalog_cand_counts = {u: 0 for u in evaluation_users}
        catalog_cand_recalls = {u: 0.0 for u in evaluation_users}
        union_cand_counts = {u: 0 for u in evaluation_users}
        union_cand_recalls = {u: 0.0 for u in evaluation_users}
        als_only_counts = {u: 0 for u in evaluation_users}
        als_only_recalls = {u: 0.0 for u in evaluation_users}
        bpr_only_counts = {u: 0 for u in evaluation_users}
        bpr_only_recalls = {u: 0.0 for u in evaluation_users}

        for idx, user_id in enumerate(warm_users, start=1):
            if idx == 1 or idx % 500 == 0 or idx == len(warm_users):
                progress.update(
                    idx, len(warm_users), "Scoring warm test users across models"
                )
            u_idx = user_index_lookup[user_id]
            relevant = truth[user_id]
            als_cat = als_item_emb @ als_user_emb[u_idx]
            bpr_cat = bpr_item_emb @ bpr_user_emb[u_idx]
            gnn_cat_by_key = {
                key: emb[1] @ emb[0][u_idx] for key, emb in rank_embeddings.items()
            }

            all_cat_rankings["ALS"][user_id] = _rank_items(
                catalog_ids, als_cat, MAX_K
            )
            all_cat_rankings["BPR"][user_id] = _rank_items(
                catalog_ids, bpr_cat, MAX_K
            )
            for key, gnn_cat in gnn_cat_by_key.items():
                gnn_all_cat_rankings[key][user_id] = _rank_items(
                    catalog_ids, gnn_cat, MAX_K
                )
            all_cat_rankings["LightGCN"][user_id] = gnn_all_cat_rankings[
                all_cat_gnn_key
            ][user_id]

            als_cat_norm = _normalized(als_cat)
            bpr_cat_norm = _normalized(bpr_cat)
            ac_ab_w = all_cat_sel["als_bpr"]["weights"]
            all_cat_rankings["ALS+BPR"][user_id] = _rank_items(
                catalog_ids,
                ac_ab_w["w_als"] * als_cat_norm
                + ac_ab_w["w_bpr"] * bpr_cat_norm,
                MAX_K,
            )

            catalog_cand_counts[user_id] = catalog_size
            catalog_cand_recalls[user_id] = (
                len(relevant.intersection(map(int, catalog_ids))) / len(relevant)
            )

            sets_u = warm_candidate_sets[user_id]
            union_idx = sets_u["union_indices"]
            als_idx = sets_u["als_indices"]
            bpr_idx = sets_u["bpr_indices"]

            union_items = catalog_ids[union_idx]
            als_u = als_cat[union_idx]
            bpr_u = bpr_cat[union_idx]
            als_u_norm = _normalized(als_u)
            bpr_u_norm = _normalized(bpr_u)

            shared_rankings["ALS"][user_id] = _rank_items(
                union_items, als_u, MAX_K
            )
            shared_rankings["BPR"][user_id] = _rank_items(
                union_items, bpr_u, MAX_K
            )
            for key, gnn_cat in gnn_cat_by_key.items():
                gnn_shared_rankings[key][user_id] = _rank_items(
                    union_items, gnn_cat[union_idx], MAX_K
                )
            shared_rankings["LightGCN"][user_id] = gnn_shared_rankings[
                shared_gnn_key
            ][user_id]

            sc_ab_w = shared_sel["als_bpr"]["weights"]
            shared_rankings["ALS+BPR"][user_id] = _rank_items(
                union_items,
                sc_ab_w["w_als"] * als_u_norm + sc_ab_w["w_bpr"] * bpr_u_norm,
                MAX_K,
            )

            ac_hyb_w = all_cat_sel["hybrid"]["weights"]
            ac_gnn_u_norm = _normalized(gnn_cat_by_key[all_cat_gnn_key][union_idx])
            all_cat_rankings["Hybrid"][user_id] = _rank_items(
                union_items,
                ac_hyb_w["w_als"] * als_u_norm
                + ac_hyb_w["w_bpr"] * bpr_u_norm
                + ac_hyb_w["w_gnn"] * ac_gnn_u_norm,
                MAX_K,
            )

            sc_hyb_w = shared_sel["hybrid"]["weights"]
            sc_gnn_u_norm = _normalized(gnn_cat_by_key[shared_gnn_key][union_idx])
            sc_hyb_scores = (
                sc_hyb_w["w_als"] * als_u_norm
                + sc_hyb_w["w_bpr"] * bpr_u_norm
                + sc_hyb_w["w_gnn"] * sc_gnn_u_norm
            )
            shared_rankings["Hybrid"][user_id] = _rank_items(
                union_items, sc_hyb_scores, MAX_K
            )

            # Fusion ablations (shared_candidate)
            fusion_rankings["lightgcn_only"][user_id] = shared_rankings["LightGCN"][
                user_id
            ]
            fusion_rankings["als_bpr_selected"][user_id] = shared_rankings[
                "ALS+BPR"
            ][user_id]
            fusion_rankings["hybrid_equal_weight"][user_id] = _rank_items(
                union_items,
                (als_u_norm + bpr_u_norm + sc_gnn_u_norm) / 3.0,
                MAX_K,
            )
            fusion_rankings["hybrid_selected"][user_id] = shared_rankings["Hybrid"][
                user_id
            ]

            # Candidate source ablations (locked shared_candidate Hybrid weights)
            source_ablation_rankings["candidate_source_union"][user_id] = (
                shared_rankings["Hybrid"][user_id]
            )
            for src_name, src_idx in (
                ("candidate_source_als_only", als_idx),
                ("candidate_source_bpr_only", bpr_idx),
            ):
                src_items = catalog_ids[src_idx]
                src_scores = (
                    sc_hyb_w["w_als"] * _normalized(als_cat[src_idx])
                    + sc_hyb_w["w_bpr"] * _normalized(bpr_cat[src_idx])
                    + sc_hyb_w["w_gnn"]
                    * _normalized(gnn_cat_by_key[shared_gnn_key][src_idx])
                )
                source_ablation_rankings[src_name][user_id] = _rank_items(
                    src_items, src_scores, MAX_K
                )

            union_cand_counts[user_id] = len(union_items)
            union_cand_recalls[user_id] = (
                len(relevant.intersection(map(int, union_items))) / len(relevant)
            )
            als_only_counts[user_id] = len(als_idx)
            als_only_recalls[user_id] = (
                len(relevant.intersection(map(int, catalog_ids[als_idx])))
                / len(relevant)
            )
            bpr_only_counts[user_id] = len(bpr_idx)
            bpr_only_recalls[user_id] = (
                len(relevant.intersection(map(int, catalog_ids[bpr_idx])))
                / len(relevant)
            )

        mc_tidy_rows: list[dict[str, Any]] = []
        per_user_rows: list[dict[str, Any]] = []
        for protocol in PROTOCOLS:
            proto_sel = locked[protocol]
            proto_rankings = (
                all_cat_rankings if protocol == "all_catalog" else shared_rankings
            )
            for model_name in MODEL_NAMES:
                loss_val = ""
                graph_val = ""
                if model_name in ("LightGCN", "Hybrid"):
                    loss_val = proto_sel["lightgcn"]["loss"]
                    graph_val = proto_sel["lightgcn"]["graph_variant"]
                if protocol == "all_catalog" and model_name != "Hybrid":
                    c_counts = catalog_cand_counts
                    c_recalls = catalog_cand_recalls
                else:
                    c_counts = union_cand_counts
                    c_recalls = union_cand_recalls
                t_rows, u_rows, _ = _evaluate_model_rankings(
                    proto_rankings[model_name],
                    truth,
                    scopes,
                    catalog_size,
                    c_counts,
                    union_cand_counts,
                    c_recalls,
                    run_id=run_id,
                    split_config=split_config,
                    seed=seed,
                    protocol=protocol,
                    model_name=model_name,
                    loss_name=loss_val,
                    graph_variant=graph_val,
                    ablation="",
                    experiment_config_sha256=experiment_config_sha256,
                    collect_per_user=True,
                    warm_user_ids=warm_user_ids,
                )
                mc_tidy_rows.extend(t_rows)
                per_user_rows.extend(u_rows)

    with progress.task("Evaluate test-set category graph ablation"):
        cat_metric_rows: list[dict[str, Any]] = []
        cat_per_user_rows: list[dict[str, Any]] = []
        cat_summary_rows: list[dict[str, Any]] = []
        ablation_rows: list[dict[str, Any]] = []

        for protocol in PROTOCOLS:
            if protocol == "shared_candidate":
                c_counts = union_cand_counts
                c_recalls = union_cand_recalls
                c_hash = union_pair_hash
                variant_rankings = gnn_shared_rankings
            else:
                c_counts = catalog_cand_counts
                c_recalls = catalog_cand_recalls
                c_hash = catalog_hash
                variant_rankings = gnn_all_cat_rankings

            for loss_name in LOSS_CONFIGS:
                off_key = f"{loss_name}/{USER_ITEM}"
                on_key = f"{loss_name}/{USER_ITEM_CATEGORY}"
                on_meta = upstream["rank_graph_meta"][on_key]
                common_meta = {
                    "candidate_hash": c_hash,
                    "user_item_edge_hash": on_meta["user_item_edge_hash"],
                    "category_link_coverage": on_meta["category_link_coverage"],
                    "item_category_edge_count": on_meta["item_category_edge_count"],
                }

                off_t_rows, _, off_per_user = _evaluate_model_rankings(
                    variant_rankings[off_key],
                    truth,
                    scopes,
                    catalog_size,
                    c_counts,
                    union_cand_counts,
                    c_recalls,
                    run_id=run_id,
                    split_config=split_config,
                    seed=seed,
                    protocol=protocol,
                    model_name="LightGCN",
                    loss_name=loss_name,
                    graph_variant=USER_ITEM,
                    ablation="category_off",
                    experiment_config_sha256=experiment_config_sha256,
                )
                on_t_rows, _, on_per_user = _evaluate_model_rankings(
                    variant_rankings[on_key],
                    truth,
                    scopes,
                    catalog_size,
                    c_counts,
                    union_cand_counts,
                    c_recalls,
                    run_id=run_id,
                    split_config=split_config,
                    seed=seed,
                    protocol=protocol,
                    model_name="LightGCN",
                    loss_name=loss_name,
                    graph_variant=USER_ITEM_CATEGORY,
                    ablation="category_on",
                    experiment_config_sha256=experiment_config_sha256,
                )
                ablation_rows.extend(off_t_rows)
                ablation_rows.extend(on_t_rows)
                for row in off_t_rows + on_t_rows:
                    cat_metric_rows.append({**row, **common_meta})

                for scope, scope_users in scopes.items():
                    for user_id in scope_users:
                        off_50 = off_per_user[user_id][50]
                        on_50 = on_per_user[user_id][50]
                        cat_per_user_rows.append(
                            {
                                "dataset": "retailrocket",
                                "run_id": run_id,
                                "experiment_phase": "base",
                                "split_config": split_config,
                                "evaluation_split": "test",
                                "seed": seed,
                                "comparison_protocol": protocol,
                                "loss": loss_name,
                                "scope": scope,
                                "user_id": user_id,
                                "is_warm": user_id in warm_user_ids,
                                "positive_count": len(truth[user_id]),
                                "candidate_count": c_counts[user_id],
                                "ndcg_at_50_ui_only": off_50["ndcg"],
                                "ndcg_at_50_ui_item_category": on_50["ndcg"],
                                "ndcg_at_50_delta": on_50["ndcg"] - off_50["ndcg"],
                                "recall_at_50_ui_only": off_50["recall"],
                                "recall_at_50_ui_item_category": on_50["recall"],
                                "recall_at_50_delta": on_50["recall"]
                                - off_50["recall"],
                                **common_meta,
                            }
                        )
                    for cutoff in K_VALUES:
                        for metric in ("ndcg", "recall"):
                            off_vals = np.asarray(
                                [
                                    off_per_user[u][cutoff][metric]
                                    for u in scope_users
                                ],
                                dtype=np.float64,
                            )
                            on_vals = np.asarray(
                                [
                                    on_per_user[u][cutoff][metric]
                                    for u in scope_users
                                ],
                                dtype=np.float64,
                            )
                            deltas = on_vals - off_vals
                            cat_summary_rows.append(
                                {
                                    "dataset": "retailrocket",
                                    "run_id": run_id,
                                    "experiment_phase": "base",
                                    "split_config": split_config,
                                    "evaluation_split": "test",
                                    "seed": seed,
                                    "comparison_protocol": protocol,
                                    "model": "LightGCN",
                                    "loss": loss_name,
                                    "scope": scope,
                                    "k": cutoff,
                                    "metric": metric,
                                    "category_off_mean": float(off_vals.mean()),
                                    "category_on_mean": float(on_vals.mean()),
                                    "category_delta_mean": float(deltas.mean()),
                                    "category_delta_std": (
                                        float(deltas.std(ddof=1))
                                        if len(deltas) > 1
                                        else float("nan")
                                    ),
                                    "paired_user_count": len(deltas),
                                    **common_meta,
                                }
                            )

    with progress.task("Evaluate test-set fusion and candidate source ablations"):
        sc_loss = shared_sel["lightgcn"]["loss"]
        sc_graph = shared_sel["lightgcn"]["graph_variant"]
        fusion_specs = (
            ("lightgcn_only", "LightGCN", sc_loss, sc_graph),
            ("als_bpr_selected", "ALS+BPR", "", ""),
            ("hybrid_equal_weight", "Hybrid", sc_loss, sc_graph),
            ("hybrid_selected", "Hybrid", sc_loss, sc_graph),
        )
        for ablation_name, model_name, loss_val, graph_val in fusion_specs:
            t_rows, _, _ = _evaluate_model_rankings(
                fusion_rankings[ablation_name],
                truth,
                scopes,
                catalog_size,
                union_cand_counts,
                union_cand_counts,
                union_cand_recalls,
                run_id=run_id,
                split_config=split_config,
                seed=seed,
                protocol="shared_candidate",
                model_name=model_name,
                loss_name=loss_val,
                graph_variant=graph_val,
                ablation=ablation_name,
                experiment_config_sha256=experiment_config_sha256,
            )
            ablation_rows.extend(t_rows)

        source_specs = (
            ("candidate_source_als_only", als_only_counts, als_only_recalls),
            ("candidate_source_bpr_only", bpr_only_counts, bpr_only_recalls),
            ("candidate_source_union", union_cand_counts, union_cand_recalls),
        )
        for ablation_name, src_counts, src_recalls in source_specs:
            t_rows, _, _ = _evaluate_model_rankings(
                source_ablation_rankings[ablation_name],
                truth,
                scopes,
                catalog_size,
                src_counts,
                union_cand_counts,
                src_recalls,
                run_id=run_id,
                split_config=split_config,
                seed=seed,
                protocol="shared_candidate",
                model_name="Hybrid",
                loss_name=sc_loss,
                graph_variant=sc_graph,
                ablation=ablation_name,
                experiment_config_sha256=experiment_config_sha256,
            )
            ablation_rows.extend(t_rows)

    with progress.task("Write final test evaluation artifacts, timings, and hashes"):
        finished_utc = datetime.now(timezone.utc).isoformat()
        elapsed_seconds = time.perf_counter() - started
        mc_df = pd.DataFrame(mc_tidy_rows, columns=list(TIDY_METRIC_COLUMNS))
        wide_df = _build_wide_metrics(mc_tidy_rows)
        per_user_df = pd.DataFrame(per_user_rows)
        cat_metrics_df = pd.DataFrame(cat_metric_rows)
        cat_per_user_df = pd.DataFrame(cat_per_user_rows)
        cat_summary_df = pd.DataFrame(cat_summary_rows)
        ablation_df = pd.DataFrame(ablation_rows, columns=list(TIDY_METRIC_COLUMNS))
        timing_df = _assemble_timing_rows(
            split_config=split_config,
            seed=seed,
            retrieve_config=upstream["retrieve_config"],
            rank_configs=upstream["rank_configs"],
            mc_config=upstream["mc_config"],
            inv_config=upstream["inv_config"],
            eval_started_utc=started_utc,
            eval_finished_utc=finished_utc,
            eval_elapsed=elapsed_seconds,
        )

        frames_to_write = (
            ("model_comparison.csv", mc_df),
            ("experiment_metrics.csv", mc_df),
            ("seed_metrics_wide.csv", wide_df),
            ("per_user_metrics.csv", per_user_df),
            ("candidate_comparison.csv", candidate_comparison_df),
            ("candidate_jaccard_per_user.csv", jaccard_df),
            ("test_retrieval_user_coverage.csv", coverage_df),
            ("category_ablation_metrics.csv", cat_metrics_df),
            ("category_ablation_per_user.csv", cat_per_user_df),
            ("category_ablation_summary.csv", cat_summary_df),
            ("ablation_metrics.csv", ablation_df),
            ("timing_metrics.csv", timing_df),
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
            run_config.update(
                {
                    "experiment_config_sha256": experiment_config_sha256,
                    "timing_seconds": {"final_test_evaluation": elapsed_seconds},
                    "user_summary": {
                        "test_all_users": len(evaluation_users),
                        "test_warm_users": len(warm_users),
                        "test_cold_users": len(evaluation_users) - len(warm_users),
                    },
                    "test_candidate_pair_sha256": union_pair_hash,
                    "artifacts": {
                        path.name: sha256_file(path)
                        for path in sorted(temp_dir.glob("*.csv"))
                    },
                    "created_at_utc": finished_utc,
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
