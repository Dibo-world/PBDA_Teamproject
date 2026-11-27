"""Train LightGCN rankers on immutable Retrieve candidate unions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn.functional as functional

if __package__:
    from .preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from .progress import ProgressReporter
    from .retrieve import (
        EVENT_WEIGHTS,
        POSITIVE_EVENTS,
        RETRIEVE_STAGE_VERSION,
        UniformNegativeSampler,
    )
else:
    from preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from progress import ProgressReporter
    from retrieve import (
        EVENT_WEIGHTS,
        POSITIVE_EVENTS,
        RETRIEVE_STAGE_VERSION,
        UniformNegativeSampler,
    )


TRAIN_COLUMNS = ("event_id", "timestamp", "user_id", "item_id", "event_type")
LOSS_CONFIGS = {
    "loss_infonce": {"negative_count": 32, "temperature": 0.2},
    "loss_bpr": {"negative_count": 1, "temperature": None},
}
GRAPH_VARIANTS = ("graph_ui_only", "graph_ui_item_category")
RANK_STAGE_VERSION = 1
CANDIDATE_COLUMNS = ("user_id", "item_id", "als_score", "bpr_score")
RANKED_COLUMNS = (
    "user_id",
    "item_id",
    "als_score",
    "bpr_score",
    "gnn_score",
    "als_norm",
    "bpr_norm",
    "gnn_norm",
    "final_score",
    "rank",
)


@dataclass(frozen=True)
class TrainingGraph:
    user_ids: np.ndarray
    item_ids: np.ndarray
    category_ids: np.ndarray
    user_item_pairs: np.ndarray
    item_category_pairs: np.ndarray
    event_users: np.ndarray
    event_items: np.ndarray
    event_weights: np.ndarray
    nodes: pd.DataFrame
    edges: pd.DataFrame
    node_counts: pd.DataFrame
    train_cutoff: int
    category_link_coverage: float


class LightGCN(torch.nn.Module):
    def __init__(self, node_count: int, embedding_dim: int, layers: int) -> None:
        super().__init__()
        self.layers = layers
        self.embedding = torch.nn.Embedding(node_count, embedding_dim)
        torch.nn.init.normal_(self.embedding.weight, std=0.1)

    def propagate(self, adjacency: torch.Tensor) -> torch.Tensor:
        current = self.embedding.weight
        layer_embeddings = [current]
        for _ in range(self.layers):
            current = torch.sparse.mm(adjacency, current)
            layer_embeddings.append(current)
        return torch.stack(layer_embeddings, dim=0).mean(dim=0)


def _validate_interactions(frame: pd.DataFrame, name: str) -> None:
    missing = set(TRAIN_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing canonical columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{name} contains no interactions")
    if frame[list(TRAIN_COLUMNS)].isna().any().any():
        raise ValueError(f"{name} contains null canonical values")
    if not set(frame["event_type"].unique()).issubset(EVENT_WEIGHTS):
        raise ValueError(f"{name} contains unsupported event types")


def _latest_train_categories(
    category_history: pd.DataFrame,
    item_ids: np.ndarray,
    train_cutoff: int,
) -> pd.DataFrame:
    required = {
        "timestamp",
        "item_id",
        "category_id",
        "source_file",
        "source_row_index",
    }
    missing = required.difference(category_history.columns)
    if missing:
        raise ValueError(
            f"category_history.csv is missing columns: {sorted(missing)}"
        )
    eligible = category_history.loc[
        category_history["item_id"].isin(item_ids)
        & category_history["timestamp"].le(train_cutoff)
    ].copy()
    if eligible.empty:
        return eligible
    return (
        eligible.sort_values(
            ["timestamp", "source_file", "source_row_index"], kind="stable"
        )
        .drop_duplicates("item_id", keep="last")
        .sort_values("item_id", kind="stable")
        .reset_index(drop=True)
    )


def _build_training_graph(
    train: pd.DataFrame,
    category_history: pd.DataFrame,
    graph_variant: str,
) -> TrainingGraph:
    if graph_variant not in GRAPH_VARIANTS:
        raise ValueError(f"unsupported graph variant: {graph_variant}")
    _validate_interactions(train, "train.csv")

    user_ids = np.sort(train["user_id"].unique().astype(np.int64))
    item_ids = np.sort(train["item_id"].unique().astype(np.int64))
    user_indices = np.searchsorted(
        user_ids, train["user_id"].to_numpy(dtype=np.int64)
    )
    item_indices = np.searchsorted(
        item_ids, train["item_id"].to_numpy(dtype=np.int64)
    )
    event_pairs = np.column_stack((user_indices, item_indices)).astype(np.int64)
    user_item_pairs = np.unique(event_pairs, axis=0)
    event_weights = (
        train["event_type"].map(EVENT_WEIGHTS).to_numpy(dtype=np.float32)
    )
    event_weights /= event_weights.mean()
    train_cutoff = int(train["timestamp"].max())

    if graph_variant == "graph_ui_item_category":
        latest_categories = _latest_train_categories(
            category_history, item_ids, train_cutoff
        )
        category_ids = np.sort(
            latest_categories["category_id"].unique().astype(np.int64)
        )
        if len(latest_categories):
            category_indices = np.searchsorted(
                category_ids,
                latest_categories["category_id"].to_numpy(dtype=np.int64),
            )
            category_item_indices = np.searchsorted(
                item_ids, latest_categories["item_id"].to_numpy(dtype=np.int64)
            )
            item_category_pairs = np.column_stack(
                (category_item_indices, category_indices)
            ).astype(np.int64)
        else:
            item_category_pairs = np.empty((0, 2), dtype=np.int64)
    else:
        category_ids = np.empty(0, dtype=np.int64)
        item_category_pairs = np.empty((0, 2), dtype=np.int64)

    user_count = len(user_ids)
    item_count = len(item_ids)
    category_count = len(category_ids)
    user_nodes = pd.DataFrame(
        {
            "node_id": np.arange(user_count, dtype=np.int64),
            "node_type": "user",
            "entity_id": user_ids,
        }
    )
    item_nodes = pd.DataFrame(
        {
            "node_id": user_count + np.arange(item_count, dtype=np.int64),
            "node_type": "item",
            "entity_id": item_ids,
        }
    )
    category_nodes = pd.DataFrame(
        {
            "node_id": user_count
            + item_count
            + np.arange(category_count, dtype=np.int64),
            "node_type": "category",
            "entity_id": category_ids,
        }
    )
    nodes = pd.concat(
        [user_nodes, item_nodes, category_nodes], ignore_index=True
    )

    ui_edges = pd.DataFrame(
        {
            "source_node_id": user_item_pairs[:, 0],
            "target_node_id": user_count + user_item_pairs[:, 1],
            "edge_type": "user_item",
        }
    )
    if len(item_category_pairs):
        category_edges = pd.DataFrame(
            {
                "source_node_id": user_count + item_category_pairs[:, 0],
                "target_node_id": user_count
                + item_count
                + item_category_pairs[:, 1],
                "edge_type": "item_category",
            }
        )
    else:
        category_edges = pd.DataFrame(
            columns=["source_node_id", "target_node_id", "edge_type"]
        )
    edges = pd.concat([ui_edges, category_edges], ignore_index=True)
    coverage = len(item_category_pairs) / item_count if item_count else 0.0
    node_counts = pd.DataFrame.from_records(
        [
            {
                "node_type": "user",
                "node_count": user_count,
                "edge_type": "user_item",
                "edge_count": len(user_item_pairs),
                "category_link_coverage": coverage,
            },
            {
                "node_type": "item",
                "node_count": item_count,
                "edge_type": "user_item",
                "edge_count": len(user_item_pairs),
                "category_link_coverage": coverage,
            },
            {
                "node_type": "category",
                "node_count": category_count,
                "edge_type": "item_category",
                "edge_count": len(item_category_pairs),
                "category_link_coverage": coverage,
            },
        ]
    )
    return TrainingGraph(
        user_ids=user_ids,
        item_ids=item_ids,
        category_ids=category_ids,
        user_item_pairs=user_item_pairs,
        item_category_pairs=item_category_pairs,
        event_users=event_pairs[:, 0],
        event_items=event_pairs[:, 1],
        event_weights=event_weights,
        nodes=nodes,
        edges=edges,
        node_counts=node_counts,
        train_cutoff=train_cutoff,
        category_link_coverage=coverage,
    )


def _normalized_adjacency(
    graph: TrainingGraph,
    training: bool,
    edge_dropout: float,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    ui_pairs = graph.user_item_pairs
    if training and edge_dropout:
        keep = rng.random(len(ui_pairs)) >= edge_dropout
        ui_pairs = ui_pairs[keep]

    user_count = len(graph.user_ids)
    item_count = len(graph.item_ids)
    node_count = user_count + item_count + len(graph.category_ids)
    item_category_pairs = graph.item_category_pairs
    if len(ui_pairs):
        ui_sources = ui_pairs[:, 0]
        ui_targets = user_count + ui_pairs[:, 1]
    else:
        ui_sources = np.empty(0, dtype=np.int64)
        ui_targets = np.empty(0, dtype=np.int64)
    if len(item_category_pairs):
        category_sources = user_count + item_category_pairs[:, 0]
        category_targets = user_count + item_count + item_category_pairs[:, 1]
    else:
        category_sources = np.empty(0, dtype=np.int64)
        category_targets = np.empty(0, dtype=np.int64)

    source = np.concatenate((ui_sources, category_sources))
    target = np.concatenate((ui_targets, category_targets))
    row = np.concatenate((source, target))
    column = np.concatenate((target, source))
    degree = np.bincount(row, minlength=node_count)
    if len(row):
        inverse_sqrt_degree = np.zeros(node_count, dtype=np.float32)
        nonzero = degree > 0
        inverse_sqrt_degree[nonzero] = degree[nonzero] ** -0.5
        values = inverse_sqrt_degree[row] * inverse_sqrt_degree[column]
        indices = torch.as_tensor(
            np.vstack((row, column)), dtype=torch.long, device=device
        )
        weights = torch.as_tensor(values, dtype=torch.float32, device=device)
    else:
        indices = torch.empty((2, 0), dtype=torch.long, device=device)
        weights = torch.empty((0,), dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(
        indices,
        weights,
        (node_count, node_count),
        check_invariants=False,
        device=device,
    ).coalesce()


def _validation_truth(validation: pd.DataFrame) -> dict[int, set[int]]:
    positives = validation.loc[validation["event_type"].isin(POSITIVE_EVENTS)]
    return {
        int(user_id): set(group["item_id"].astype(int))
        for user_id, group in positives.groupby("user_id", sort=True)
    }


def _candidate_scores(
    candidates: pd.DataFrame,
    graph: TrainingGraph,
    embeddings: np.ndarray,
) -> pd.DataFrame:
    result = candidates.loc[:, CANDIDATE_COLUMNS].copy()
    users = result["user_id"].to_numpy(dtype=np.int64)
    items = result["item_id"].to_numpy(dtype=np.int64)
    user_indices = np.searchsorted(graph.user_ids, users)
    item_indices = np.searchsorted(graph.item_ids, items)
    valid_users = user_indices < len(graph.user_ids)
    valid_items = item_indices < len(graph.item_ids)
    valid_users &= graph.user_ids[np.minimum(user_indices, len(graph.user_ids) - 1)] == users
    valid_items &= graph.item_ids[np.minimum(item_indices, len(graph.item_ids) - 1)] == items

    scores = np.zeros(len(result), dtype=np.float32)
    valid = valid_users & valid_items
    if valid.any():
        item_offset = len(graph.user_ids)
        scores[valid] = np.einsum(
            "ij,ij->i",
            embeddings[user_indices[valid]],
            embeddings[item_offset + item_indices[valid]],
        )
    result["gnn_score"] = scores
    for score_column, normalized_column in (
        ("als_score", "als_norm"),
        ("bpr_score", "bpr_norm"),
        ("gnn_score", "gnn_norm"),
    ):
        grouped = result.groupby("user_id", sort=False)[score_column]
        minimum = grouped.transform("min").to_numpy(dtype=np.float64)
        maximum = grouped.transform("max").to_numpy(dtype=np.float64)
        values = result[score_column].to_numpy(dtype=np.float64)
        span = maximum - minimum
        normalized = np.zeros(len(result), dtype=np.float32)
        nonconstant = span > 0
        normalized[nonconstant] = (
            (values[nonconstant] - minimum[nonconstant]) / span[nonconstant]
        ).astype(np.float32)
        result[normalized_column] = normalized
    return result


def _rank_candidates(scores: pd.DataFrame) -> pd.DataFrame:
    ranked = scores.copy()
    ranked["final_score"] = (
        ranked["als_norm"] + ranked["bpr_norm"] + ranked["gnn_norm"]
    ) / 3.0
    ranked = ranked.sort_values(
        ["user_id", "final_score", "item_id"],
        ascending=[True, False, True],
        kind="stable",
    ).reset_index(drop=True)
    ranked["rank"] = ranked.groupby("user_id", sort=False).cumcount() + 1
    return ranked.loc[:, RANKED_COLUMNS]


def _ndcg_at_50(
    ranked: pd.DataFrame,
    truth: dict[int, set[int]],
) -> float:
    if not truth:
        raise ValueError("validation.csv contains no positive users")
    top = ranked.loc[ranked["rank"] <= 50]
    predictions = {
        int(user_id): group["item_id"].astype(int).tolist()
        for user_id, group in top.groupby("user_id", sort=False)
    }
    discounts = 1.0 / np.log2(np.arange(2, 52, dtype=np.float64))
    ndcgs: list[float] = []
    for user_id, relevant in truth.items():
        items = predictions.get(user_id, [])
        hits = np.fromiter(
            (item_id in relevant for item_id in items), dtype=np.float64
        )
        dcg = float(np.sum(hits * discounts[: len(hits)]))
        ideal_length = min(len(relevant), 50)
        ideal_dcg = float(np.sum(discounts[:ideal_length]))
        ndcgs.append(dcg / ideal_dcg if ideal_dcg else 0.0)
    return float(np.mean(ndcgs))


def _loss_batch(
    embeddings: torch.Tensor,
    users: torch.Tensor,
    positive_items: torch.Tensor,
    negative_items: torch.Tensor,
    weights: torch.Tensor,
    loss_name: str,
    temperature: float | None,
) -> tuple[torch.Tensor | None, float]:
    user_vectors = embeddings[users]
    positive_vectors = embeddings[positive_items]
    negative_vectors = embeddings[negative_items.clamp_min(0)]
    valid_negatives = negative_items >= 0
    valid_rows = valid_negatives.any(dim=1)
    if not valid_rows.any():
        return None, 0.0

    user_vectors = user_vectors[valid_rows]
    positive_vectors = positive_vectors[valid_rows]
    negative_vectors = negative_vectors[valid_rows]
    valid_negatives = valid_negatives[valid_rows]
    pair_weights = weights[valid_rows]
    positive_scores = (user_vectors * positive_vectors).sum(dim=1, keepdim=True)
    negative_scores = torch.einsum(
        "bd,bnd->bn", user_vectors, negative_vectors
    )

    if loss_name == "loss_infonce":
        if temperature is None:
            raise ValueError("InfoNCE requires a temperature")
        masked_negative_scores = negative_scores.masked_fill(
            ~valid_negatives, -torch.inf
        )
        logits = torch.cat((positive_scores, masked_negative_scores), dim=1)
        logits = logits / temperature
        per_pair_loss = functional.cross_entropy(
            logits,
            torch.zeros(len(logits), dtype=torch.long, device=logits.device),
            reduction="none",
        )
    elif loss_name == "loss_bpr":
        per_negative_loss = functional.softplus(
            negative_scores - positive_scores
        )
        per_negative_loss = per_negative_loss.masked_fill(~valid_negatives, 0.0)
        per_pair_loss = per_negative_loss.sum(dim=1) / valid_negatives.sum(
            dim=1
        ).clamp_min(1)
    else:
        raise ValueError(f"unsupported LightGCN loss: {loss_name}")

    weighted_sum = (per_pair_loss * pair_weights).sum()
    return weighted_sum, float(pair_weights.detach().sum())


def _score_validation(
    model: LightGCN,
    adjacency: torch.Tensor,
    graph: TrainingGraph,
    candidates: pd.DataFrame,
    truth: dict[int, set[int]],
) -> tuple[float, np.ndarray, pd.DataFrame]:
    model.eval()
    with torch.no_grad():
        embeddings = model.propagate(adjacency).detach().cpu().numpy()
    scores = _candidate_scores(candidates, graph, embeddings)
    ranked = _rank_candidates(scores)
    return _ndcg_at_50(ranked, truth), embeddings, ranked


def _fit_ranker(
    graph: TrainingGraph,
    candidates: pd.DataFrame,
    truth: dict[int, set[int]],
    loss_name: str,
    seed: int,
    embedding_dim: int,
    layers: int,
    edge_dropout: float,
    learning_rate: float,
    batch_size: int,
    max_epochs: int,
    min_epochs: int,
    patience: int,
    device: torch.device,
    progress: ProgressReporter,
) -> tuple[np.ndarray, list[dict[str, Any]], int, float]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    else:
        torch.set_num_threads(8)
    rng = np.random.default_rng(seed)
    unique_pairs = np.unique(
        np.column_stack((graph.event_users, graph.event_items)), axis=0
    )
    negative_sampler = UniformNegativeSampler(unique_pairs, len(graph.item_ids))
    loss_config = LOSS_CONFIGS[loss_name]
    negative_count = int(loss_config["negative_count"])
    temperature = loss_config["temperature"]
    if temperature is not None:
        temperature = float(temperature)
    model = LightGCN(
        len(graph.nodes), embedding_dim=embedding_dim, layers=layers
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    event_users = torch.as_tensor(graph.event_users, dtype=torch.long, device=device)
    event_items = torch.as_tensor(graph.event_items, dtype=torch.long, device=device)
    event_weights = torch.as_tensor(
        graph.event_weights, dtype=torch.float32, device=device
    )
    all_rows = np.arange(len(graph.event_users), dtype=np.int64)
    best_ndcg = -1.0
    best_epoch = 0
    best_embeddings: np.ndarray | None = None
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    validation_adjacency = _normalized_adjacency(
        graph, False, 0.0, rng, device
    )

    for epoch in range(1, max_epochs + 1):
        model.train()
        adjacency = _normalized_adjacency(
            graph, True, edge_dropout, rng, device
        )
        optimizer.zero_grad(set_to_none=True)
        propagated = model.propagate(adjacency)
        batch_embeddings = propagated.detach().requires_grad_(True)
        order = rng.permutation(all_rows)
        epoch_loss_sum = 0.0
        epoch_weight_sum = 0.0

        for batch_start in range(0, len(order), batch_size):
            batch_rows = order[batch_start : batch_start + batch_size]
            user_indices = graph.event_users[batch_rows]
            sampled = negative_sampler.sample(
                np.repeat(user_indices, negative_count), rng
            ).reshape(len(batch_rows), negative_count)
            users = event_users[batch_rows]
            positives = event_items[batch_rows] + len(graph.user_ids)
            negatives = torch.as_tensor(
                sampled + len(graph.user_ids),
                dtype=torch.long,
                device=device,
            )
            weighted_loss, weight_sum = _loss_batch(
                batch_embeddings,
                users,
                positives,
                negatives,
                event_weights[batch_rows],
                loss_name,
                temperature,
            )
            if weighted_loss is None:
                continue
            weighted_loss.backward()
            epoch_loss_sum += float(weighted_loss.detach())
            epoch_weight_sum += weight_sum

        if epoch_weight_sum <= 0 or batch_embeddings.grad is None:
            raise ValueError(
                "LightGCN negative sampler found no usable unobserved items"
            )
        batch_embeddings.grad.div_(epoch_weight_sum)
        torch.autograd.backward(propagated, batch_embeddings.grad)
        optimizer.step()

        validation_ndcg, selected_embeddings, _ = _score_validation(
            model,
            validation_adjacency,
            graph,
            candidates,
            truth,
        )
        train_loss = epoch_loss_sum / epoch_weight_sum
        improved = validation_ndcg > best_ndcg
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_ndcg_at_50": validation_ndcg,
                "checkpoint_selected": False,
            }
        )
        if improved:
            best_ndcg = validation_ndcg
            best_epoch = epoch
            best_embeddings = selected_embeddings
            stale_epochs = 0
        else:
            stale_epochs += 1
        progress.update(
            epoch,
            max_epochs,
            f"{loss_name} epoch {epoch}/{max_epochs}; "
            f"validation NDCG@50={validation_ndcg:.6f}; "
            f"best={best_ndcg:.6f}",
        )
        if epoch >= min_epochs and stale_epochs >= patience:
            progress.detail(
                f"Early stopping at epoch {epoch}; selected epoch={best_epoch}, "
                f"validation NDCG@50={best_ndcg:.6f}."
            )
            break

    if best_embeddings is None:
        raise RuntimeError("LightGCN did not produce a validation-selected checkpoint")
    for record in history:
        record["checkpoint_selected"] = record["epoch"] == best_epoch
    progress.detail(
        f"Selected {loss_name} epoch {best_epoch}; validation NDCG@50="
        f"{best_ndcg:.6f}; training time={time.perf_counter() - started:.1f}s."
    )
    return best_embeddings, history, best_epoch, best_ndcg


def _write_embeddings(
    path: Path,
    entity_column: str,
    entity_ids: np.ndarray,
    values: np.ndarray,
    offset: int,
) -> None:
    embedding_dim = values.shape[1]
    frame = pd.DataFrame(
        values[offset : offset + len(entity_ids)],
        columns=[f"embedding_{index:03d}" for index in range(embedding_dim)],
    )
    frame.insert(0, entity_column, entity_ids)
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.9g")


def _resolve_device(name: str) -> torch.device:
    if name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch installation has no available CUDA device"
        )
    return torch.device(
        "cuda" if name == "auto" and torch.cuda.is_available() else (
            "cpu" if name == "auto" else name
        )
    )


def _rank_environment(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device": device.type,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),
    }


def _load_and_validate_inputs(
    run_dir: Path,
    split_dir: Path,
    retrieve_dir: Path,
    run_id: str,
    split_config: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest_path = run_dir / "manifest.json"
    retrieve_config_path = retrieve_dir / "model_config.json"
    for required in (manifest_path, retrieve_config_path):
        if not required.is_file():
            raise FileNotFoundError(f"required upstream artifact not found: {required}")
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

    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    category_path = run_dir / "category_history.csv"
    candidates_path = retrieve_dir / "als_bpr_candidates_union.csv"
    for required in (train_path, validation_path, category_path, candidates_path):
        if not required.is_file():
            raise FileNotFoundError(f"required Rank input not found: {required}")

    expected_inputs = retrieve_config.get("training_inputs", {}).get("sha256", {})
    for name, path in (("train.csv", train_path), ("validation.csv", validation_path)):
        expected = expected_inputs.get(name)
        if expected and sha256_file(path) != expected:
            raise ValueError(f"{name} hash differs from the Retrieve training input")
    expected_candidates = retrieve_config.get("artifacts", {}).get(
        "als_bpr_candidates_union.csv"
    )
    if expected_candidates and sha256_file(candidates_path) != expected_candidates:
        raise ValueError("Retrieve candidate union hash does not match model_config.json")
    expected_category = manifest.get("artifacts", {}).get("category_history.csv")
    if expected_category and sha256_file(category_path) != expected_category:
        raise ValueError("category_history.csv hash does not match manifest.json")

    train = pd.read_csv(train_path, usecols=list(TRAIN_COLUMNS))
    validation = pd.read_csv(validation_path, usecols=list(TRAIN_COLUMNS))
    _validate_interactions(train, "train.csv")
    _validate_interactions(validation, "validation.csv")
    category_history = pd.read_csv(category_path)
    candidates = pd.read_csv(candidates_path, usecols=list(CANDIDATE_COLUMNS))
    if candidates[list(CANDIDATE_COLUMNS)].isna().any().any():
        raise ValueError("Retrieve candidate union contains null values")
    if candidates.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Retrieve candidate union contains duplicate user-item rows")
    return train, validation, category_history, candidates


def _train_output(
    output_dir: Path,
    graph: TrainingGraph,
    candidates: pd.DataFrame,
    validation: pd.DataFrame,
    train_path: Path,
    validation_path: Path,
    category_path: Path,
    candidate_path: Path,
    manifest_path: Path,
    code_dir: Path,
    run_id: str,
    split_config: str,
    seed: int,
    loss_name: str,
    graph_variant: str,
    embedding_dim: int,
    layers: int,
    edge_dropout: float,
    learning_rate: float,
    batch_size: int,
    max_epochs: int,
    min_epochs: int,
    patience: int,
    device: torch.device,
    progress: ProgressReporter,
) -> None:
    retrieve_dir = candidate_path.parent
    input_hashes = {
        "train.csv": sha256_file(train_path),
        "validation.csv": sha256_file(validation_path),
        "category_history.csv": sha256_file(category_path),
        "preprocessing_manifest.json": sha256_file(manifest_path),
        "retrieve_model_config.json": sha256_file(retrieve_dir / "model_config.json"),
        "candidate_union.csv": sha256_file(candidate_path),
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    training_started = time.perf_counter()
    temp_path = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    try:
        graph.nodes.to_csv(temp_path / "nodes.csv", index=False, lineterminator="\n")
        graph.edges.to_csv(temp_path / "edges.csv", index=False, lineterminator="\n")
        graph.node_counts.to_csv(
            temp_path / "node_counts.csv", index=False, lineterminator="\n"
        )
        truth = _validation_truth(validation)
        fit_started = time.perf_counter()
        embeddings, history, selected_epoch, selected_ndcg = _fit_ranker(
            graph,
            candidates,
            truth,
            loss_name,
            seed,
            embedding_dim,
            layers,
            edge_dropout,
            learning_rate,
            batch_size,
            max_epochs,
            min_epochs,
            patience,
            device,
            progress,
        )
        fit_seconds = time.perf_counter() - fit_started
        _write_embeddings(
            temp_path / "user_embeddings.csv",
            "user_id",
            graph.user_ids,
            embeddings,
            0,
        )
        item_offset = len(graph.user_ids)
        _write_embeddings(
            temp_path / "item_embeddings.csv",
            "item_id",
            graph.item_ids,
            embeddings,
            item_offset,
        )
        category_offset = item_offset + len(graph.item_ids)
        _write_embeddings(
            temp_path / "category_embeddings.csv",
            "category_id",
            graph.category_ids,
            embeddings,
            category_offset,
        )
        pd.DataFrame.from_records(history).to_csv(
            temp_path / "training_history.csv",
            index=False,
            lineterminator="\n",
            float_format="%.9g",
        )
        scores = _candidate_scores(candidates, graph, embeddings)
        ranked = _rank_candidates(scores)
        scores.to_csv(
            temp_path / "candidate_scores.csv",
            index=False,
            lineterminator="\n",
            float_format="%.9g",
        )
        ranked.to_csv(
            temp_path / "ranked_candidates.csv",
            index=False,
            lineterminator="\n",
            float_format="%.9g",
        )

        artifact_paths = sorted(
            path for path in temp_path.rglob("*") if path.is_file()
        )
        artifact_hashes: dict[str, str] = {}
        for index, path in enumerate(artifact_paths, start=1):
            progress.detail(f"Hashing output {path.name} ({index}/{len(artifact_paths)}).")
            artifact_hashes[path.name] = sha256_file(path)
        environment = _rank_environment(device)
        config = {
            "dataset": "retailrocket",
            "run_id": run_id,
            "split_config": split_config,
            "seed": seed,
            "phase": "rank",
            "stage_version": RANK_STAGE_VERSION,
            "loss": loss_name,
            "graph_variant": graph_variant,
            "training_inputs": {
                "paths": {
                    "train": str(train_path),
                    "validation": str(validation_path),
                    "category_history": str(category_path),
                    "candidate_union": str(candidate_path),
                },
                "sha256": input_hashes,
            },
            "model_parameters": {
                "embedding_dim": embedding_dim,
                "layers": layers,
                "edge_dropout": edge_dropout,
                "optimizer": "Adam",
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "max_epochs": max_epochs,
                "min_epochs": min_epochs,
                "patience": patience,
                "negative_sampler": "uniform_excluding_train_history",
                "loss": LOSS_CONFIGS[loss_name],
                "selected_epoch": selected_epoch,
                "validation_ndcg_at_50": selected_ndcg,
            },
            "graph": {
                "train_cutoff_timestamp": graph.train_cutoff,
                "user_count": len(graph.user_ids),
                "item_count": len(graph.item_ids),
                "category_count": len(graph.category_ids),
                "user_item_edge_count": len(graph.user_item_pairs),
                "item_category_edge_count": len(graph.item_category_pairs),
                "category_link_coverage": graph.category_link_coverage,
                "edge_dropout_applied_to": "user_item_only_during_training",
                "normalization": "symmetric_degree_normalized",
            },
            "selection": {
                "metric": "validation all-user NDCG@50",
                "test_used_for_selection": False,
            },
            "environment": environment,
            "timing_seconds": {
                "training_and_validation": fit_seconds,
                "artifact_writing_and_hashing": (
                    time.perf_counter() - training_started - fit_seconds
                ),
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "code_sha256": sha256_code(code_dir),
            "artifacts": artifact_hashes,
        }
        (temp_path / "model_config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _publish_run_directory(temp_path, output_dir)
    finally:
        if temp_path.exists():
            shutil.rmtree(temp_path, ignore_errors=True)


def run_rank_training(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int = 42,
    embedding_dim: int = 64,
    layers: int = 3,
    edge_dropout: float = 0.1,
    learning_rate: float = 0.001,
    batch_size: int = 8192,
    max_epochs: int = 200,
    min_epochs: int = 20,
    patience: int = 30,
    device: str = "auto",
) -> list[Path]:
    if split_config not in {"80-10-10", "70-10-20"}:
        raise ValueError("split_config must be 80-10-10 or 70-10-20")
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    if seed < 0 or embedding_dim < 1 or layers < 0 or batch_size < 1:
        raise ValueError("seed, embedding_dim, layers, and batch_size are invalid")
    if not 0 <= edge_dropout < 1:
        raise ValueError("edge_dropout must be in [0, 1)")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if (
        max_epochs < 1
        or min_epochs < 1
        or min_epochs > max_epochs
        or patience < 1
    ):
        raise ValueError(
            "epoch settings must satisfy 1 <= min_epochs <= max_epochs and patience > 0"
        )
    resolved_device = _resolve_device(device)
    run_dir = Path(processed_root) / run_id
    split_dir = run_dir / f"split_{split_config}"
    retrieve_dir = split_dir / "retrieve" / f"seed_{seed}"
    rank_root = split_dir / "rank"
    outputs = [
        rank_root / loss_name / graph_variant / f"seed_{seed}"
        for loss_name in LOSS_CONFIGS
        for graph_variant in GRAPH_VARIANTS
    ]
    existing = [path for path in outputs if path.exists()]
    if existing and len(existing) != len(outputs):
        raise FileExistsError(
            "Rank outputs are incomplete; refusing to mix existing and newly trained "
            f"variants; use a new run_id/seed: {existing[0]}"
        )

    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    category_path = run_dir / "category_history.csv"
    candidate_path = retrieve_dir / "als_bpr_candidates_union.csv"
    manifest_path = run_dir / "manifest.json"
    train, validation, category_history, candidates = _load_and_validate_inputs(
        run_dir,
        split_dir,
        retrieve_dir,
        run_id,
        split_config,
        seed,
    )
    if existing:
        expected_input_hashes = {
            "train.csv": sha256_file(train_path),
            "validation.csv": sha256_file(validation_path),
            "category_history.csv": sha256_file(category_path),
            "preprocessing_manifest.json": sha256_file(manifest_path),
            "retrieve_model_config.json": sha256_file(
                retrieve_dir / "model_config.json"
            ),
            "candidate_union.csv": sha256_file(candidate_path),
        }
        for loss_name in LOSS_CONFIGS:
            for graph_variant in GRAPH_VARIANTS:
                output_dir = (
                    rank_root / loss_name / graph_variant / f"seed_{seed}"
                )
                expected_model_parameters = {
                    "embedding_dim": embedding_dim,
                    "layers": layers,
                    "edge_dropout": edge_dropout,
                    "optimizer": "Adam",
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "max_epochs": max_epochs,
                    "min_epochs": min_epochs,
                    "patience": patience,
                    "negative_sampler": "uniform_excluding_train_history",
                    "loss": LOSS_CONFIGS[loss_name],
                }
                if not _verify_reusable_artifact_directory(
                    output_dir,
                    config_filename="model_config.json",
                    stage=f"Rank {loss_name}/{graph_variant}",
                    expected_fields={
                        "dataset": "retailrocket",
                        "run_id": run_id,
                        "split_config": split_config,
                        "seed": seed,
                        "phase": "rank",
                        "stage_version": RANK_STAGE_VERSION,
                        "loss": loss_name,
                        "graph_variant": graph_variant,
                        "training_inputs": {"sha256": expected_input_hashes},
                        "model_parameters": expected_model_parameters,
                        "environment": _rank_environment(resolved_device),
                    },
                ):
                    raise RuntimeError(
                        f"Rank output unexpectedly disappeared: {output_dir}"
                    )
        print(
            "Reusing verified Rank artifacts for all loss/graph variants: "
            f"{rank_root}"
        )
        return outputs

    progress = ProgressReporter(total_steps=1 + len(LOSS_CONFIGS) * len(GRAPH_VARIANTS))
    with progress.task("Load train-only graph inputs and build graph variants"):
        graph_variants = {
            graph_variant: _build_training_graph(
                train, category_history, graph_variant
            )
            for graph_variant in GRAPH_VARIANTS
        }
        progress.detail(
            f"Train rows={len(train):,}; users={len(graph_variants[GRAPH_VARIANTS[0]].user_ids):,}; "
            f"items={len(graph_variants[GRAPH_VARIANTS[0]].item_ids):,}; "
            f"validation candidate rows={len(candidates):,}."
        )

    code_dir = Path(__file__).resolve().parent
    results: list[Path] = []
    for loss_name in LOSS_CONFIGS:
        for graph_variant in GRAPH_VARIANTS:
            output_dir = (
                rank_root / loss_name / graph_variant / f"seed_{seed}"
            )
            graph = graph_variants[graph_variant]
            with progress.task(f"Train {loss_name} on {graph_variant}"):
                _train_output(
                    output_dir,
                    graph,
                    candidates,
                    validation,
                    train_path,
                    validation_path,
                    category_path,
                    candidate_path,
                    manifest_path,
                    code_dir,
                    run_id,
                    split_config,
                    seed,
                    loss_name,
                    graph_variant,
                    embedding_dim,
                    layers,
                    edge_dropout,
                    learning_rate,
                    batch_size,
                    max_epochs,
                    min_epochs,
                    patience,
                    resolved_device,
                    progress,
                )
            results.append(output_dir)
    return results
