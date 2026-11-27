"""Evaluate paired validation metrics for LightGCN category graph ablations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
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
    from .retrieve import POSITIVE_EVENTS, RETRIEVE_STAGE_VERSION
    from .rank import GRAPH_VARIANTS, LOSS_CONFIGS, RANK_STAGE_VERSION
else:
    from preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from retrieve import POSITIVE_EVENTS, RETRIEVE_STAGE_VERSION
    from rank import GRAPH_VARIANTS, LOSS_CONFIGS, RANK_STAGE_VERSION


K_VALUES = (5, 10, 20, *range(30, 201, 10))
USER_ITEM = "graph_ui_only"
USER_ITEM_CATEGORY = "graph_ui_item_category"
CATEGORY_ABLATION_STAGE_VERSION = 1
SCORE_COLUMNS = ("user_id", "item_id", "als_score", "bpr_score", "gnn_score")


def _read_rank_variant(
    rank_dir: Path,
    run_id: str,
    split_config: str,
    seed: int,
    loss_name: str,
    graph_variant: str,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, float, int]:
    config_path = rank_dir / "model_config.json"
    scores_path = rank_dir / "candidate_scores.csv"
    edges_path = rank_dir / "edges.csv"
    counts_path = rank_dir / "node_counts.csv"
    for path in (config_path, scores_path, edges_path, counts_path):
        if not path.is_file():
            raise FileNotFoundError(f"required Rank artifact not found: {path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("dataset") != "retailrocket"
        or config.get("run_id") != run_id
        or config.get("split_config") != split_config
        or config.get("seed") != seed
        or config.get("loss") != loss_name
        or config.get("graph_variant") != graph_variant
        or config.get("stage_version", 1) != RANK_STAGE_VERSION
    ):
        raise ValueError(f"Rank config identity does not match: {config_path}")

    artifact_hashes = config.get("artifacts", {})
    for name, path in (
        ("candidate_scores.csv", scores_path),
        ("edges.csv", edges_path),
        ("node_counts.csv", counts_path),
    ):
        expected = artifact_hashes.get(name)
        if not expected or sha256_file(path) != expected:
            raise ValueError(f"{name} hash differs from Rank model_config.json")

    scores = pd.read_csv(scores_path, usecols=list(SCORE_COLUMNS))
    if scores[list(SCORE_COLUMNS)].isna().any().any():
        raise ValueError(f"{scores_path.name} contains null candidate scores")
    if not np.isfinite(scores["gnn_score"].to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{scores_path.name} contains non-finite GNN scores")
    if scores.duplicated(["user_id", "item_id"]).any():
        raise ValueError(f"{scores_path.name} contains duplicate candidate pairs")

    edges = pd.read_csv(edges_path)
    required_edge_columns = {"source_node_id", "target_node_id", "edge_type"}
    if not required_edge_columns.issubset(edges.columns):
        raise ValueError(f"{edges_path.name} is missing edge columns")
    counts = pd.read_csv(counts_path)
    if "category_link_coverage" not in counts or "edge_type" not in counts:
        raise ValueError(f"{counts_path.name} is missing graph count columns")
    coverage_values = counts["category_link_coverage"].dropna().unique()
    if len(coverage_values) != 1:
        raise ValueError(f"{counts_path.name} has inconsistent category coverage")
    item_category_count = int((edges["edge_type"] == "item_category").sum())
    return config, scores, edges, float(coverage_values[0]), item_category_count


def _rank_reuse_fingerprints(
    rank_root: Path,
    run_id: str,
    split_config: str,
    seed: int,
    candidate_path: Path,
    expected_rank_inputs: dict[str, str],
) -> dict[str, dict[str, Any]]:
    retrieve_candidates = pd.read_csv(
        candidate_path,
        usecols=["user_id", "item_id", "als_score", "bpr_score"],
    ).sort_values(["user_id", "item_id"], kind="stable").reset_index(drop=True)
    fingerprints: dict[str, dict[str, Any]] = {
        "candidate_pair_sha256_by_loss": {},
        "user_item_edge_sha256_by_loss": {},
        "rank_artifact_sha256_by_variant": {},
        "category_link_coverage_by_loss": {},
        "item_category_edge_count_by_loss": {},
    }

    for loss_name in LOSS_CONFIGS:
        variants = {
            graph_variant: _read_rank_variant(
                rank_root / loss_name / graph_variant / f"seed_{seed}",
                run_id,
                split_config,
                seed,
                loss_name,
                graph_variant,
            )
            for graph_variant in GRAPH_VARIANTS
        }
        for graph_variant, (config, _, _, _, _) in variants.items():
            rank_inputs = config.get("training_inputs", {}).get("sha256", {})
            if any(
                rank_inputs.get(name) != expected_hash
                for name, expected_hash in expected_rank_inputs.items()
            ):
                raise ValueError(
                    f"{loss_name}/{graph_variant} Rank inputs differ from current artifacts"
                )
            rank_dir = rank_root / loss_name / graph_variant / f"seed_{seed}"
            fingerprints["rank_artifact_sha256_by_variant"][
                f"{loss_name}/{graph_variant}"
            ] = {
                "model_config.json": sha256_file(rank_dir / "model_config.json"),
                **config["artifacts"],
            }

        off_config, off_scores, off_edges, _, _ = variants[USER_ITEM]
        on_config, on_scores, on_edges, on_coverage, on_category_edges = (
            variants[USER_ITEM_CATEGORY]
        )
        for config in (off_config, on_config):
            if config.get("selection", {}).get("test_used_for_selection") is not False:
                raise ValueError("Rank checkpoint selection must not use test data")
        if off_config.get("training_inputs", {}).get("sha256") != on_config.get(
            "training_inputs", {}
        ).get("sha256"):
            raise ValueError(f"{loss_name} graph variants have different input hashes")
        parameter_keys = (
            "embedding_dim",
            "layers",
            "edge_dropout",
            "optimizer",
            "learning_rate",
            "batch_size",
            "max_epochs",
            "min_epochs",
            "patience",
            "negative_sampler",
            "loss",
        )
        off_parameters = off_config.get("model_parameters", {})
        on_parameters = on_config.get("model_parameters", {})
        if any(
            off_parameters.get(key) != on_parameters.get(key)
            for key in parameter_keys
        ):
            raise ValueError(f"{loss_name} graph variants have mismatched parameters")

        off_ui = off_edges.loc[off_edges["edge_type"] == "user_item"]
        on_ui = on_edges.loc[on_edges["edge_type"] == "user_item"]
        off_ui_hash = _hash_pairs(off_ui)
        if off_ui_hash != _hash_pairs(on_ui) or len(off_ui) != len(on_ui):
            raise ValueError(f"{loss_name} graph variants have different user-item edges")
        if (off_edges["edge_type"] == "item_category").any():
            raise ValueError("ui_only graph unexpectedly contains category edges")
        if not on_category_edges or not (on_edges["edge_type"] == "item_category").any():
            raise ValueError("ui_item_category graph contains no category edges")

        off_sorted = off_scores.sort_values(
            ["user_id", "item_id"], kind="stable"
        ).reset_index(drop=True)
        on_sorted = on_scores.sort_values(
            ["user_id", "item_id"], kind="stable"
        ).reset_index(drop=True)
        if not off_sorted[["user_id", "item_id"]].equals(
            on_sorted[["user_id", "item_id"]]
        ):
            raise ValueError(f"{loss_name} graph variants have different candidates")
        if not off_sorted[["user_id", "item_id"]].equals(
            retrieve_candidates[["user_id", "item_id"]]
        ):
            raise ValueError(f"{loss_name} Rank candidates differ from Retrieve union")
        for variant_scores in (off_sorted, on_sorted):
            for score_column in ("als_score", "bpr_score"):
                if not np.allclose(
                    variant_scores[score_column].to_numpy(dtype=np.float64),
                    retrieve_candidates[score_column].to_numpy(dtype=np.float64),
                    rtol=1e-7,
                    atol=1e-8,
                ):
                    raise ValueError(
                        f"{loss_name} Rank {score_column} differs from Retrieve union"
                    )

        fingerprints["candidate_pair_sha256_by_loss"][loss_name] = (
            _hash_candidate_pairs(off_scores)
        )
        fingerprints["user_item_edge_sha256_by_loss"][loss_name] = off_ui_hash
        fingerprints["category_link_coverage_by_loss"][loss_name] = on_coverage
        fingerprints["item_category_edge_count_by_loss"][loss_name] = (
            on_category_edges
        )

    return fingerprints


def _hash_pairs(pairs: pd.DataFrame) -> str:
    canonical = (
        pairs.loc[:, ["source_node_id", "target_node_id"]]
        .sort_values(["source_node_id", "target_node_id"], kind="stable")
        .reset_index(drop=True)
    )
    return hashlib.sha256(
        canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()


def _hash_candidate_pairs(scores: pd.DataFrame) -> str:
    canonical = (
        scores.loc[:, ["user_id", "item_id"]]
        .sort_values(["user_id", "item_id"], kind="stable")
        .reset_index(drop=True)
    )
    return hashlib.sha256(
        canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()


def _validation_truth(validation: pd.DataFrame) -> dict[int, set[int]]:
    required = {"user_id", "item_id", "event_type"}
    missing = required.difference(validation.columns)
    if missing:
        raise ValueError(f"validation.csv is missing columns: {sorted(missing)}")
    positives = validation.loc[validation["event_type"].isin(POSITIVE_EVENTS)]
    return {
        int(user_id): set(group["item_id"].astype(int))
        for user_id, group in positives.groupby("user_id", sort=True)
    }


def _user_metrics(
    ranked: pd.DataFrame,
    truth: dict[int, set[int]],
    users: set[int],
    cutoffs: tuple[int, ...],
) -> dict[int, dict[int, tuple[float, float]]]:
    selected = ranked.loc[ranked["user_id"].isin(users)]
    item_lists = {
        int(user_id): group["item_id"].astype(int).tolist()
        for user_id, group in selected.groupby("user_id", sort=False)
    }
    results: dict[int, dict[int, tuple[float, float]]] = {}
    for user_id in sorted(users):
        relevant = truth[user_id]
        predictions = item_lists.get(user_id, [])
        row: dict[int, tuple[float, float]] = {}
        for cutoff in cutoffs:
            top = predictions[:cutoff]
            hits = np.fromiter(
                (item_id in relevant for item_id in top),
                dtype=np.float64,
                count=len(top),
            )
            discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
            dcg = float(np.sum(hits * discounts))
            ideal_length = min(len(relevant), cutoff)
            ideal_dcg = float(
                np.sum(1.0 / np.log2(np.arange(2, ideal_length + 2)))
            )
            ndcg = dcg / ideal_dcg if ideal_dcg else 0.0
            recall = float(hits.sum() / len(relevant)) if relevant else 0.0
            row[cutoff] = (ndcg, recall)
        results[user_id] = row
    return results


def _write_outputs(
    output_dir: Path,
    run_id: str,
    split_config: str,
    seed: int,
    validation: pd.DataFrame,
    train: pd.DataFrame,
    rank_root: Path,
    split_dir: Path,
    manifest_path: Path,
    retrieve_config_path: Path,
    candidate_path: Path,
    expected_rank_inputs: dict[str, str],
) -> None:
    truth = _validation_truth(validation)
    if not truth:
        raise ValueError("validation.csv contains no positive users")
    warm_users = set(train["user_id"].astype(int).unique())
    scopes = {
        "all_users": set(truth),
        "warm_users": set(truth).intersection(warm_users),
    }
    if not scopes["warm_users"]:
        raise ValueError("validation has no positive warm users")

    results_by_loss: dict[str, dict[str, dict[int, dict[int, tuple[float, float]]]]] = {}
    metadata_by_loss: dict[str, dict[str, Any]] = {}
    candidate_counts_by_loss: dict[str, dict[int, int]] = {}
    category_on_coverage: dict[str, float] = {}
    category_on_edges: dict[str, int] = {}
    candidate_hashes: dict[str, str] = {}
    ui_hashes: dict[str, str] = {}
    rank_artifact_hashes: dict[str, dict[str, str]] = {}

    for loss_name in LOSS_CONFIGS:
        variants: dict[str, tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, float, int]] = {}
        for graph_variant in GRAPH_VARIANTS:
            variants[graph_variant] = _read_rank_variant(
                rank_root / loss_name / graph_variant / f"seed_{seed}",
                run_id,
                split_config,
                seed,
                loss_name,
                graph_variant,
            )
            rank_dir = rank_root / loss_name / graph_variant / f"seed_{seed}"
            rank_artifact_hashes[f"{loss_name}/{graph_variant}"] = {
                "model_config.json": sha256_file(rank_dir / "model_config.json"),
                **variants[graph_variant][0]["artifacts"],
            }

        for config, _, _, _, _ in variants.values():
            rank_input_hashes = config.get("training_inputs", {}).get("sha256", {})
            if any(
                rank_input_hashes.get(name) != expected_hash
                for name, expected_hash in expected_rank_inputs.items()
            ):
                raise ValueError(
                    f"{loss_name} Rank inputs differ from current pipeline artifacts"
                )
        off_config, off_scores, off_edges, off_coverage, off_category_edges = (
            variants[USER_ITEM]
        )
        on_config, on_scores, on_edges, on_coverage, on_category_edges = (
            variants[USER_ITEM_CATEGORY]
        )
        for config in (off_config, on_config):
            selection = config.get("selection", {})
            if selection.get("test_used_for_selection") is not False:
                raise ValueError("Rank checkpoint selection must not use test data")
        off_inputs = off_config.get("training_inputs", {}).get("sha256", {})
        on_inputs = on_config.get("training_inputs", {}).get("sha256", {})
        if off_inputs != on_inputs:
            raise ValueError(f"{loss_name} graph variants have different input hashes")
        off_parameters = off_config.get("model_parameters", {})
        on_parameters = on_config.get("model_parameters", {})
        parameter_keys = (
            "embedding_dim",
            "layers",
            "edge_dropout",
            "optimizer",
            "learning_rate",
            "batch_size",
            "max_epochs",
            "min_epochs",
            "patience",
            "negative_sampler",
            "loss",
        )
        if any(off_parameters.get(key) != on_parameters.get(key) for key in parameter_keys):
            raise ValueError(f"{loss_name} graph variants have mismatched parameters")

        off_ui = off_edges.loc[off_edges["edge_type"] == "user_item"]
        on_ui = on_edges.loc[on_edges["edge_type"] == "user_item"]
        off_ui_hash = _hash_pairs(off_ui)
        on_ui_hash = _hash_pairs(on_ui)
        if off_ui_hash != on_ui_hash or len(off_ui) != len(on_ui):
            raise ValueError(f"{loss_name} graph variants have different user-item edges")
        if (off_edges["edge_type"] == "item_category").any():
            raise ValueError("ui_only graph unexpectedly contains category edges")
        if not on_category_edges or not (on_edges["edge_type"] == "item_category").any():
            raise ValueError("ui_item_category graph contains no category edges")

        off_pairs = off_scores.loc[:, ["user_id", "item_id"]].sort_values(
            ["user_id", "item_id"], kind="stable"
        ).reset_index(drop=True)
        on_pairs = on_scores.loc[:, ["user_id", "item_id"]].sort_values(
            ["user_id", "item_id"], kind="stable"
        ).reset_index(drop=True)
        if not off_pairs.equals(on_pairs):
            raise ValueError(f"{loss_name} graph variants have different candidates")
        if not np.array_equal(
            off_scores.sort_values(["user_id", "item_id"], kind="stable")[
                ["als_score", "bpr_score"]
            ].to_numpy(),
            on_scores.sort_values(["user_id", "item_id"], kind="stable")[
                ["als_score", "bpr_score"]
            ].to_numpy(),
        ):
            raise ValueError(f"{loss_name} graph variants have different retrieval scores")
        retrieve_candidates = pd.read_csv(
            candidate_path,
            usecols=["user_id", "item_id", "als_score", "bpr_score"],
        )
        retrieve_pairs = retrieve_candidates.loc[:, ["user_id", "item_id"]].sort_values(
            ["user_id", "item_id"], kind="stable"
        ).reset_index(drop=True)
        if not off_pairs.equals(retrieve_pairs):
            raise ValueError(f"{loss_name} Rank candidates differ from Retrieve union")
        sorted_off = off_scores.sort_values(
            ["user_id", "item_id"], kind="stable"
        ).reset_index(drop=True)
        sorted_retrieve = retrieve_candidates.sort_values(
            ["user_id", "item_id"], kind="stable"
        ).reset_index(drop=True)
        for score_column in ("als_score", "bpr_score"):
            if not np.allclose(
                sorted_off[score_column].to_numpy(dtype=np.float64),
                sorted_retrieve[score_column].to_numpy(dtype=np.float64),
                rtol=1e-7,
                atol=1e-8,
            ):
                raise ValueError(
                    f"{loss_name} Rank {score_column} differs from Retrieve union"
                )
        candidate_hash = _hash_candidate_pairs(off_scores)
        ui_hash = off_ui_hash
        candidate_hashes[loss_name] = candidate_hash
        ui_hashes[loss_name] = ui_hash
        category_on_coverage[loss_name] = on_coverage
        category_on_edges[loss_name] = on_category_edges
        candidate_counts_by_loss[loss_name] = (
            off_scores.groupby("user_id", sort=False).size().astype(int).to_dict()
        )

        ranked_by_variant: dict[str, pd.DataFrame] = {}
        for variant, scores in (
            (USER_ITEM, off_scores),
            (USER_ITEM_CATEGORY, on_scores),
        ):
            ranked_by_variant[variant] = scores.sort_values(
                ["user_id", "gnn_score", "item_id"],
                ascending=[True, False, True],
                kind="stable",
            ).reset_index(drop=True)

        results_by_loss[loss_name] = {
            variant: _user_metrics(ranked, truth, set(truth), K_VALUES)
            for variant, ranked in ranked_by_variant.items()
        }
        metadata_by_loss[loss_name] = {
            "candidate_hash": candidate_hash,
            "user_item_edge_hash": ui_hash,
            "category_link_coverage": on_coverage,
            "item_category_edge_count": on_category_edges,
        }

    metric_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    per_user_rows: list[dict[str, Any]] = []
    for loss_name in LOSS_CONFIGS:
        off_results = results_by_loss[loss_name][USER_ITEM]
        on_results = results_by_loss[loss_name][USER_ITEM_CATEGORY]
        metadata = metadata_by_loss[loss_name]
        for scope, scope_users in scopes.items():
            for user_id in sorted(scope_users):
                off_ndcg, off_recall = off_results[user_id][50]
                on_ndcg, on_recall = on_results[user_id][50]
                per_user_rows.append(
                    {
                        "dataset": "retailrocket",
                        "run_id": run_id,
                        "experiment_phase": "base",
                        "split_config": split_config,
                        "evaluation_split": "validation",
                        "seed": seed,
                        "loss": loss_name,
                        "scope": scope,
                        "user_id": user_id,
                        "is_warm": user_id in warm_users,
                        "positive_count": len(truth[user_id]),
                        "candidate_count": candidate_counts_by_loss[loss_name].get(
                            user_id, 0
                        ),
                        "ndcg_at_50_ui_only": off_ndcg,
                        "ndcg_at_50_ui_item_category": on_ndcg,
                        "ndcg_at_50_delta": on_ndcg - off_ndcg,
                        "recall_at_50_ui_only": off_recall,
                        "recall_at_50_ui_item_category": on_recall,
                        "recall_at_50_delta": on_recall - off_recall,
                        **metadata,
                    }
                )
            for cutoff in K_VALUES:
                values_by_metric = {
                    "ndcg": (0, "ndcg_at_"),
                    "recall": (1, "recall_at_"),
                }
                for metric, (metric_index, _) in values_by_metric.items():
                    off_values = np.asarray(
                        [off_results[user_id][cutoff][metric_index] for user_id in scope_users],
                        dtype=np.float64,
                    )
                    on_values = np.asarray(
                        [on_results[user_id][cutoff][metric_index] for user_id in scope_users],
                        dtype=np.float64,
                    )
                    deltas = on_values - off_values
                    for variant, values, ablation in (
                        (USER_ITEM, off_values, "category_off"),
                        (USER_ITEM_CATEGORY, on_values, "category_on"),
                    ):
                        metric_rows.append(
                            {
                                "dataset": "retailrocket",
                                "run_id": run_id,
                                "experiment_phase": "base",
                                "split_config": split_config,
                                "evaluation_split": "validation",
                                "seed": seed,
                                "comparison_protocol": "shared_candidate",
                                "model": "LightGCN",
                                "loss": loss_name,
                                "graph_variant": variant,
                                "ablation": ablation,
                                "scope": scope,
                                "inventory_enabled": False,
                                "gamma": 1.0,
                                "k": cutoff,
                                "metric": metric,
                                "value": float(values.mean()),
                                **metadata,
                            }
                        )
                    summary_rows.append(
                        {
                            "dataset": "retailrocket",
                            "run_id": run_id,
                            "experiment_phase": "base",
                            "split_config": split_config,
                            "evaluation_split": "validation",
                            "seed": seed,
                            "comparison_protocol": "shared_candidate",
                            "model": "LightGCN",
                            "loss": loss_name,
                            "scope": scope,
                            "k": cutoff,
                            "metric": metric,
                            "category_off_mean": float(off_values.mean()),
                            "category_on_mean": float(on_values.mean()),
                            "category_delta_mean": float(deltas.mean()),
                            "category_delta_std": (
                                float(deltas.std(ddof=1))
                                if len(deltas) > 1
                                else float("nan")
                            ),
                            "paired_user_count": len(deltas),
                            **metadata,
                        }
                    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    try:
        pd.DataFrame(metric_rows).to_csv(
            temp_dir / "category_ablation_metrics.csv",
            index=False,
            lineterminator="\n",
            float_format="%.9g",
        )
        pd.DataFrame(per_user_rows).to_csv(
            temp_dir / "category_ablation_per_user.csv",
            index=False,
            lineterminator="\n",
            float_format="%.9g",
        )
        pd.DataFrame(summary_rows).to_csv(
            temp_dir / "category_ablation_summary.csv",
            index=False,
            lineterminator="\n",
            float_format="%.9g",
        )
        artifacts = {
            path.name: sha256_file(path)
            for path in sorted(temp_dir.glob("*.csv"))
        }
        config = {
            "dataset": "retailrocket",
            "run_id": run_id,
            "split_config": split_config,
            "seed": seed,
            "phase": "category_ablation",
            "stage_version": CATEGORY_ABLATION_STAGE_VERSION,
            "evaluation_split": "validation",
            "comparison_protocol": "shared_candidate",
            "ranking_score": "gnn_score",
            "cutoffs": list(K_VALUES),
            "losses": list(LOSS_CONFIGS),
            "graph_variants": list(GRAPH_VARIANTS),
            "inputs": {
                "train_sha256": sha256_file(split_dir / "train.csv"),
                "validation_sha256": sha256_file(split_dir / "validation.csv"),
                "preprocessing_manifest_sha256": sha256_file(manifest_path),
                "retrieve_model_config_sha256": sha256_file(retrieve_config_path),
                "candidate_union_sha256": sha256_file(candidate_path),
                "candidate_pair_sha256_by_loss": candidate_hashes,
                "user_item_edge_sha256_by_loss": ui_hashes,
                "rank_artifact_sha256_by_variant": rank_artifact_hashes,
            },
            "category_graph": {
                "link_coverage_by_loss": category_on_coverage,
                "item_category_edge_count_by_loss": category_on_edges,
            },
            "artifacts": artifacts,
            "code_sha256": sha256_code(Path(__file__).resolve().parent),
        }
        (temp_dir / "model_config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _publish_run_directory(temp_dir, output_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def run_category_ablation(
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

    run_dir = Path(processed_root) / run_id
    split_dir = run_dir / f"split_{split_config}"
    rank_root = split_dir / "rank"
    retrieve_dir = split_dir / "retrieve" / f"seed_{seed}"
    manifest_path = run_dir / "manifest.json"
    retrieve_config_path = retrieve_dir / "model_config.json"
    candidate_path = retrieve_dir / "als_bpr_candidates_union.csv"
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    category_path = run_dir / "category_history.csv"
    for path in (
        manifest_path,
        retrieve_config_path,
        candidate_path,
        train_path,
        validation_path,
        category_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required Category ablation input not found: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    retrieve_config = json.loads(
        retrieve_config_path.read_text(encoding="utf-8")
    )
    if manifest.get("dataset") != "retailrocket" or manifest.get("run_id") != run_id:
        raise ValueError("preprocessing manifest dataset/run_id does not match")
    if manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION:
        raise ValueError("preprocessing artifact stage version is incompatible")
    if (
        retrieve_config.get("dataset") != "retailrocket"
        or retrieve_config.get("run_id") != run_id
        or retrieve_config.get("split_config") != split_config
        or retrieve_config.get("seed") != seed
    ):
        raise ValueError("Retrieve config dataset/run/split/seed does not match")
    if retrieve_config.get("stage_version", 1) != RETRIEVE_STAGE_VERSION:
        raise ValueError("Retrieve artifact stage version is incompatible")
    expected_manifest_hash = retrieve_config.get("training_inputs", {}).get(
        "sha256", {}
    ).get("preprocessing_manifest.json")
    expected_candidate_hash = retrieve_config.get("artifacts", {}).get(
        "als_bpr_candidates_union.csv"
    )
    expected_category_hash = manifest.get("artifacts", {}).get("category_history.csv")
    if not expected_manifest_hash or sha256_file(manifest_path) != expected_manifest_hash:
        raise ValueError("preprocessing manifest hash differs from Retrieve config")
    if not expected_candidate_hash or sha256_file(candidate_path) != expected_candidate_hash:
        raise ValueError("candidate union hash differs from Retrieve config")
    if not expected_category_hash or sha256_file(category_path) != expected_category_hash:
        raise ValueError("category_history.csv hash differs from preprocessing manifest")

    for filename, path in (
        ("train.csv", train_path),
        ("validation.csv", validation_path),
    ):
        expected_hash = retrieve_config.get("training_inputs", {}).get(
            "sha256", {}
        ).get(filename)
        if not expected_hash or sha256_file(path) != expected_hash:
            raise ValueError(f"{filename} hash differs from Retrieve config")

    expected_rank_inputs = {
        "train.csv": sha256_file(train_path),
        "validation.csv": sha256_file(validation_path),
        "category_history.csv": sha256_file(category_path),
        "preprocessing_manifest.json": sha256_file(manifest_path),
        "retrieve_model_config.json": sha256_file(retrieve_config_path),
        "candidate_union.csv": sha256_file(candidate_path),
    }
    output_dir = split_dir / "category_ablation" / f"seed_{seed}"
    if output_dir.exists():
        fingerprints = _rank_reuse_fingerprints(
            rank_root,
            run_id,
            split_config,
            seed,
            candidate_path,
            expected_rank_inputs,
        )
        existing_config = json.loads(
            (output_dir / "model_config.json").read_text(encoding="utf-8")
        )
        expected_output_inputs = {
            "train_sha256": expected_rank_inputs["train.csv"],
            "validation_sha256": expected_rank_inputs["validation.csv"],
            "preprocessing_manifest_sha256": expected_rank_inputs[
                "preprocessing_manifest.json"
            ],
            "retrieve_model_config_sha256": expected_rank_inputs[
                "retrieve_model_config.json"
            ],
            "candidate_union_sha256": expected_rank_inputs["candidate_union.csv"],
            "candidate_pair_sha256_by_loss": fingerprints[
                "candidate_pair_sha256_by_loss"
            ],
            "user_item_edge_sha256_by_loss": fingerprints[
                "user_item_edge_sha256_by_loss"
            ],
        }
        existing_inputs = existing_config.get("inputs", {})
        if "rank_artifact_sha256_by_variant" in existing_inputs:
            expected_output_inputs["rank_artifact_sha256_by_variant"] = fingerprints[
                "rank_artifact_sha256_by_variant"
            ]
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage="Category ablation",
            expected_fields={
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "category_ablation",
                "stage_version": CATEGORY_ABLATION_STAGE_VERSION,
                "evaluation_split": "validation",
                "comparison_protocol": "shared_candidate",
                "ranking_score": "gnn_score",
                "cutoffs": list(K_VALUES),
                "losses": list(LOSS_CONFIGS),
                "graph_variants": list(GRAPH_VARIANTS),
                "inputs": expected_output_inputs,
                "category_graph": {
                    "link_coverage_by_loss": fingerprints[
                        "category_link_coverage_by_loss"
                    ],
                    "item_category_edge_count_by_loss": fingerprints[
                        "item_category_edge_count_by_loss"
                    ],
                },
            },
        ):
            raise RuntimeError("Category ablation output unexpectedly disappeared")
        print(f"Reusing verified Category ablation artifacts: {output_dir}")
        return output_dir
    train = pd.read_csv(train_path, usecols=["user_id"])
    validation = pd.read_csv(
        validation_path, usecols=["user_id", "item_id", "event_type"]
    )
    _write_outputs(
        output_dir,
        run_id,
        split_config,
        seed,
        validation,
        train,
        rank_root,
        split_dir,
        manifest_path,
        retrieve_config_path,
        candidate_path,
        expected_rank_inputs,
    )
    return output_dir
