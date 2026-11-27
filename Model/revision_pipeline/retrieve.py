"""Train ALS/BPR retrievers and persist validation candidate artifacts."""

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
from scipy.sparse import csr_matrix
from scipy.sparse import spmatrix
import torch
from threadpoolctl import threadpool_limits

if __package__:
    from .candidate_analysis import (
        CANDIDATE_K_VALUES,
        build_candidate_artifacts,
        rank_factor_candidates,
        validation_recall_at_k,
    )
    from .preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from .progress import ProgressReporter
else:
    from candidate_analysis import (
        CANDIDATE_K_VALUES,
        build_candidate_artifacts,
        rank_factor_candidates,
        validation_recall_at_k,
    )
    from preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from progress import ProgressReporter


EVENT_WEIGHTS = {"view": 1.0, "addtocart": 6.0, "transaction": 12.0}
RETRIEVE_STAGE_VERSION = 1
POSITIVE_EVENTS = ("addtocart", "transaction")
HALF_LIFE_DAYS = 7.0
ALS_CHECKPOINTS = (32, 64, 128, 256)
ALS_ALPHA = 2.0
ALS_REGULARIZATION = 0.02
FACTORS = 128
ALS_THREADS = 8
BPR_REGULARIZATION = 0.03
BPR_LEARNING_RATE = 0.001
BPR_BATCH_SIZE = 65_536
BPR_MAX_EPOCHS = 128
BPR_MIN_EPOCHS = 20
BPR_PATIENCE = 10
BPR_VALIDATION_K = 50
MILLISECONDS_PER_DAY = 86_400_000.0
TRAIN_COLUMNS = ("event_id", "timestamp", "user_id", "item_id", "event_type")


@dataclass(frozen=True)
class TrainingData:
    user_ids: np.ndarray
    item_ids: np.ndarray
    pair_weights: np.ndarray
    als_matrix: csr_matrix
    popularity: np.ndarray
    train_pairs: np.ndarray


class _NegativeSampler:
    """Sample catalog items from fixed probabilities, excluding user history."""

    def __init__(
        self,
        pairs: np.ndarray,
        item_count: int,
        probabilities: np.ndarray,
    ) -> None:
        if item_count < 1:
            raise ValueError("negative sampling requires at least one catalog item")
        self.item_count = int(item_count)
        unique_pairs = np.unique(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=0)
        if len(unique_pairs) and (
            unique_pairs[:, 0].min() < 0
            or unique_pairs[:, 1].min() < 0
            or unique_pairs[:, 1].max() >= item_count
        ):
            raise ValueError("negative-sampling pair is outside the compact index range")
        self.keys = unique_pairs[:, 0] * self.item_count + unique_pairs[:, 1]
        self.user_counts = (
            np.bincount(unique_pairs[:, 0]) if len(unique_pairs) else np.zeros(0, dtype=int)
        )
        starts = (
            np.r_[0, np.flatnonzero(np.diff(unique_pairs[:, 0])) + 1, len(unique_pairs)]
            if len(unique_pairs)
            else np.asarray([0])
        )
        self.blocked = {
            int(unique_pairs[start, 0]): unique_pairs[start:end, 1]
            for start, end in zip(starts[:-1], starts[1:])
        }
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if (
            probabilities.shape != (item_count,)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or probabilities.sum() <= 0
        ):
            raise ValueError(
                "negative-sampling probabilities must be a finite nonnegative "
                "vector matching the catalog with a positive sum"
            )
        self.probabilities = probabilities / probabilities.sum()

    def sample(self, users: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        negatives = rng.choice(
            self.item_count, size=len(users), replace=True, p=self.probabilities
        )
        counts = np.zeros(len(users), dtype=np.int64)
        known_users = (users >= 0) & (users < len(self.user_counts))
        counts[known_users] = self.user_counts[users[known_users]]
        active = counts < self.item_count
        negatives[~active] = -1

        def find_collisions() -> np.ndarray:
            values = users * self.item_count + negatives
            locations = np.searchsorted(self.keys, values)
            collisions = np.zeros(len(users), dtype=bool)
            valid = active & (locations < len(self.keys))
            collisions[valid] = self.keys[locations[valid]] == values[valid]
            return collisions

        collisions = find_collisions()
        for _ in range(64):
            if not collisions.any():
                return negatives
            rows = np.flatnonzero(collisions)
            negatives[rows] = rng.choice(
                self.item_count,
                size=len(rows),
                replace=True,
                p=self.probabilities,
            )
            collisions = find_collisions()

        for user_id in np.unique(users[collisions]):
            rows = np.flatnonzero((users == user_id) & collisions)
            forbidden = self.blocked.get(int(user_id), np.empty(0, dtype=np.int64))
            if len(forbidden) >= self.item_count:
                negatives[rows] = -1
                continue
            allowed_probabilities = self.probabilities.copy()
            allowed_probabilities[forbidden] = 0.0
            total = allowed_probabilities.sum()
            if total <= 0:
                negatives[rows] = -1
                continue
            negatives[rows] = rng.choice(
                self.item_count,
                size=len(rows),
                replace=True,
                p=allowed_probabilities / total,
            )
        return negatives


class PopularityNegativeSampler(_NegativeSampler):
    """Sample by train-pair popularity while excluding known user items."""

    def __init__(
        self,
        pairs: np.ndarray,
        item_count: int,
        popularity: np.ndarray,
    ) -> None:
        popularity = np.asarray(popularity, dtype=np.float64)
        if popularity.shape != (item_count,) or not np.isfinite(popularity).all():
            raise ValueError("item popularity must be a finite vector matching the catalog")
        super().__init__(pairs, item_count, np.maximum(popularity, 1.0))


class UniformNegativeSampler(_NegativeSampler):
    """Sample uniformly while excluding known user items."""

    def __init__(self, pairs: np.ndarray, item_count: int) -> None:
        super().__init__(pairs, item_count, np.ones(item_count, dtype=np.float64))


def _make_negative_sampler(
    name: str,
    pairs: np.ndarray,
    item_count: int,
    popularity: np.ndarray,
) -> _NegativeSampler:
    if name == "popularity":
        return PopularityNegativeSampler(pairs, item_count, popularity)
    if name == "uniform":
        return UniformNegativeSampler(pairs, item_count)
    raise ValueError("negative sampler must be 'uniform' or 'popularity'")


def _validate_events(frame: pd.DataFrame, name: str) -> None:
    missing = set(TRAIN_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing canonical columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{name} contains no interactions")
    if frame[list(TRAIN_COLUMNS)].isna().any().any():
        raise ValueError(f"{name} contains null canonical values")
    if not set(frame["event_type"].unique()).issubset(EVENT_WEIGHTS):
        raise ValueError(f"{name} contains unsupported event types")


def _positive_truth(validation: pd.DataFrame) -> dict[int, set[int]]:
    positives = validation.loc[validation["event_type"].isin(POSITIVE_EVENTS)]
    return {
        int(user_id): set(map(int, group["item_id"].unique()))
        for user_id, group in positives.groupby("user_id", sort=True)
    }


def _build_training_data(train: pd.DataFrame) -> TrainingData:
    _validate_events(train, "train.csv")
    user_ids = np.sort(train["user_id"].unique().astype(np.int64))
    item_ids = np.sort(train["item_id"].unique().astype(np.int64))
    user_indices = np.searchsorted(user_ids, train["user_id"].to_numpy(dtype=np.int64))
    item_indices = np.searchsorted(item_ids, train["item_id"].to_numpy(dtype=np.int64))

    behavior_weights = train["event_type"].map(EVENT_WEIGHTS).to_numpy(dtype=np.float64)
    timestamps = train["timestamp"].to_numpy(dtype=np.float64)
    age_days = (timestamps.max() - timestamps) / MILLISECONDS_PER_DAY
    interaction_weights = behavior_weights * np.power(0.5, age_days / HALF_LIFE_DAYS)
    weighted_events = pd.DataFrame(
        {
            "user_index": user_indices,
            "item_index": item_indices,
            "interaction_weight": interaction_weights,
        }
    )
    pairs = weighted_events.groupby(
        ["user_index", "item_index"], sort=True, as_index=False
    )["interaction_weight"].sum()
    pair_users = pairs["user_index"].to_numpy(dtype=np.int64)
    pair_items = pairs["item_index"].to_numpy(dtype=np.int64)
    pair_weights = pairs["interaction_weight"].to_numpy(dtype=np.float32)
    if not np.isfinite(pair_weights).all() or np.any(pair_weights <= 0):
        raise ValueError("training interaction weights must be finite and positive")

    confidence = 1.0 + ALS_ALPHA * pair_weights
    als_matrix = csr_matrix(
        (confidence, (pair_users, pair_items)),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float32,
    )
    popularity = np.bincount(pair_items, minlength=len(item_ids)).astype(np.float64)
    train_pairs = np.column_stack((pair_users, pair_items)).astype(np.int64)
    return TrainingData(
        user_ids=user_ids,
        item_ids=item_ids,
        pair_weights=pair_weights,
        als_matrix=als_matrix,
        popularity=popularity,
        train_pairs=train_pairs,
    )


def _build_validation_pairs(
    validation: pd.DataFrame,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positives = validation.loc[validation["event_type"].isin(POSITIVE_EVENTS)].copy()
    if positives.empty:
        raise ValueError("validation.csv contains no addtocart/transaction positives")
    user_indices = np.searchsorted(user_ids, positives["user_id"].to_numpy(dtype=np.int64))
    item_indices = np.searchsorted(item_ids, positives["item_id"].to_numpy(dtype=np.int64))
    valid = (user_indices < len(user_ids)) & (item_indices < len(item_ids))
    valid &= user_ids[np.minimum(user_indices, len(user_ids) - 1)] == positives[
        "user_id"
    ].to_numpy(dtype=np.int64)
    valid &= item_ids[np.minimum(item_indices, len(item_ids) - 1)] == positives[
        "item_id"
    ].to_numpy(dtype=np.int64)
    positives = positives.loc[valid].copy()
    if positives.empty:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32)

    positives["user_index"] = user_indices[valid]
    positives["item_index"] = item_indices[valid]
    positives["event_weight"] = positives["event_type"].map(EVENT_WEIGHTS)
    pairs = positives.groupby(
        ["user_index", "item_index"], sort=True, as_index=False
    )["event_weight"].sum()
    return (
        pairs[["user_index", "item_index"]].to_numpy(dtype=np.int64),
        pairs["event_weight"].to_numpy(dtype=np.float32),
    )


def _validation_pair_loss(
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    positive_pairs: np.ndarray,
    negative_items: np.ndarray,
    weights: np.ndarray,
    regularization: float,
) -> float | None:
    valid = negative_items >= 0
    if not valid.any():
        return None
    users = positive_pairs[valid, 0]
    positives = positive_pairs[valid, 1]
    negatives = negative_items[valid]
    pair_weights = weights[valid].astype(np.float64)
    pair_weights /= pair_weights.mean()
    user_vectors = user_factors[users]
    positive_vectors = item_factors[positives]
    negative_vectors = item_factors[negatives]
    differences = np.sum(user_vectors * (positive_vectors - negative_vectors), axis=1)
    ranking_loss = np.logaddexp(0.0, -differences)
    penalty = regularization * np.mean(
        np.sum(user_vectors**2, axis=1)
        + np.sum(positive_vectors**2, axis=1)
        + np.sum(negative_vectors**2, axis=1)
    )
    return float(np.mean(ranking_loss * pair_weights) + penalty)


def _resolve_device(device: str) -> torch.device:
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch installation has no available CUDA device"
        )
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _als_solve_factors(
    confidence: spmatrix,
    fixed_factors: np.ndarray,
    regularization: float,
    progress: ProgressReporter | None = None,
    progress_offset: int = 0,
    progress_total: int = 1,
    progress_label: str = "ALS factor updates",
) -> np.ndarray:
    """Solve one side of implicit-feedback ALS from a CSR confidence matrix."""
    confidence = confidence.tocsr()
    if fixed_factors.ndim != 2 or fixed_factors.shape[0] != confidence.shape[1]:
        raise ValueError("fixed factors must match the confidence matrix dimensions")
    if regularization <= 0:
        raise ValueError("ALS regularization must be positive")

    factor_count = fixed_factors.shape[1]
    identity = np.eye(factor_count, dtype=np.float64) * regularization
    fixed = np.asarray(fixed_factors, dtype=np.float64)
    gram = fixed.T @ fixed
    solved = np.empty((confidence.shape[0], factor_count), dtype=np.float64)
    row_update_interval = max(1, confidence.shape[0] // 5)

    for row in range(confidence.shape[0]):
        start = confidence.indptr[row]
        end = confidence.indptr[row + 1]
        indices = confidence.indices[start:end]
        values = confidence.data[start:end].astype(np.float64, copy=False)
        observed_factors = fixed[indices]

        normal = gram.copy()
        if len(indices):
            normal += (observed_factors.T * (values - 1.0)) @ observed_factors
            target = observed_factors.T @ values
        else:
            target = np.zeros(factor_count, dtype=np.float64)
        normal += identity
        solved[row] = np.linalg.solve(normal, target)

        if progress is not None and (
            (row + 1) % row_update_interval == 0 or row + 1 == confidence.shape[0]
        ):
            progress.update(
                progress_offset + row + 1,
                progress_total,
                f"{progress_label} ({row + 1}/{confidence.shape[0]} entities)",
            )

    return solved.astype(np.float32)


def _fit_als(
    data: TrainingData,
    validation_truth: dict[int, set[int]],
    seed: int,
    factors: int,
    iterations: int,
    regularization: float,
    progress: ProgressReporter,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int]:
    if iterations < 1:
        raise ValueError("ALS iterations must be at least 1")
    checkpoint_iterations = tuple(
        sorted({step for step in ALS_CHECKPOINTS if step <= iterations} | {iterations})
    )
    train_user_set = set(map(int, data.user_ids))
    warm_user_ids = np.asarray(
        [user_id for user_id in sorted(validation_truth) if user_id in train_user_set],
        dtype=np.int64,
    )
    warm_user_indices = np.searchsorted(data.user_ids, warm_user_ids)
    checkpoint_states: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    history: list[dict[str, Any]] = []
    update_interval = max(1, iterations // 20)
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    user_factors = rng.normal(0.0, 0.01, size=(len(data.user_ids), factors)).astype(
        np.float32
    )
    item_factors = rng.normal(0.0, 0.01, size=(len(data.item_ids), factors)).astype(
        np.float32
    )
    transposed_confidence = data.als_matrix.T.tocsr()
    entities_per_iteration = len(data.user_ids) + len(data.item_ids)
    progress_total = iterations * entities_per_iteration

    with threadpool_limits(limits=1, user_api="blas"):
        for iteration in range(1, iterations + 1):
            iteration_started = time.perf_counter()
            iteration_offset = (iteration - 1) * entities_per_iteration
            user_factors = _als_solve_factors(
                data.als_matrix,
                item_factors,
                regularization,
                progress,
                iteration_offset,
                progress_total,
                f"ALS iteration {iteration}/{iterations}: users",
            )
            item_factors = _als_solve_factors(
                transposed_confidence,
                user_factors,
                regularization,
                progress,
                iteration_offset + len(data.user_ids),
                progress_total,
                f"ALS iteration {iteration}/{iterations}: items",
            )

            if iteration in checkpoint_iterations:
                ranked, _ = rank_factor_candidates(
                    warm_user_ids,
                    warm_user_indices,
                    user_factors,
                    data.item_ids,
                    item_factors,
                    k=500,
                )
                recall = validation_recall_at_k(
                    ranked, data.item_ids, validation_truth, warm_user_ids, 500
                )
                checkpoint_states[iteration] = (
                    user_factors.copy(),
                    item_factors.copy(),
                )
                history.append(
                    {
                        "iteration": iteration,
                        "elapsed_seconds": time.perf_counter() - iteration_started,
                        "validation_candidate_recall_at_500": recall,
                        "selected_checkpoint": False,
                    }
                )
                progress.detail(
                    f"ALS checkpoint {iteration}: all-user validation Recall@500={recall:.6f}"
                )
            if iteration % update_interval == 0 or iteration == iterations:
                progress.detail(
                    f"Completed ALS iteration {iteration}/{iterations} "
                    f"({time.perf_counter() - iteration_started:.1f}s)."
                )
    if set(checkpoint_iterations).difference(checkpoint_states):
        missing = sorted(set(checkpoint_iterations).difference(checkpoint_states))
        raise RuntimeError(f"ALS did not report requested checkpoints: {missing}")
    best = max(
        history,
        key=lambda record: (record["validation_candidate_recall_at_500"], -record["iteration"]),
    )
    selected_iteration = int(best["iteration"])
    best["selected_checkpoint"] = True
    best_users, best_items = checkpoint_states[selected_iteration]
    progress.detail(
        f"Selected ALS iteration {selected_iteration} with validation Recall@500="
        f"{best['validation_candidate_recall_at_500']:.6f}; "
        f"fit wall time={time.perf_counter() - started:.1f}s"
    )
    return best_users, best_items, history, selected_iteration


def _fit_bpr(
    data: TrainingData,
    validation: pd.DataFrame,
    validation_truth: dict[int, set[int]],
    seed: int,
    factors: int,
    epochs: int,
    min_epochs: int,
    patience: int,
    regularization: float,
    learning_rate: float,
    batch_size: int,
    device_name: str,
    progress: ProgressReporter,
    negative_sampler: str = "popularity",
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int, str, int | None]:
    if epochs < 1 or min_epochs < 1 or min_epochs > epochs:
        raise ValueError("BPR epochs/min_epochs must satisfy 1 <= min_epochs <= epochs")
    if patience < 1 or batch_size < 1:
        raise ValueError("BPR patience and batch_size must be positive")
    device = _resolve_device(device_name)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        torch.set_num_threads(ALS_THREADS)

    train_sampler = _make_negative_sampler(
        negative_sampler,
        data.train_pairs,
        len(data.item_ids),
        data.popularity,
    )
    val_pairs, val_weights = _build_validation_pairs(
        validation, data.user_ids, data.item_ids
    )
    val_forbidden = (
        np.vstack((data.train_pairs, val_pairs))
        if len(val_pairs)
        else data.train_pairs
    )
    validation_sampler = _make_negative_sampler(
        negative_sampler,
        val_forbidden,
        len(data.item_ids),
        data.popularity,
    )
    validation_negatives = validation_sampler.sample(
        val_pairs[:, 0], np.random.default_rng(seed + 1)
    )
    normalized_weights = data.pair_weights / data.pair_weights.mean()
    rng = np.random.default_rng(seed)

    users = torch.nn.Embedding(len(data.user_ids), factors, device=device)
    items = torch.nn.Embedding(len(data.item_ids), factors, device=device)
    torch.nn.init.normal_(users.weight, std=0.05)
    torch.nn.init.normal_(items.weight, std=0.05)
    optimizer = torch.optim.Adam(
        [users.weight, items.weight], lr=learning_rate
    )

    train_user_set = set(map(int, data.user_ids))
    warm_user_ids = np.asarray(
        [user_id for user_id in sorted(validation_truth) if user_id in train_user_set],
        dtype=np.int64,
    )
    warm_user_indices = np.searchsorted(data.user_ids, warm_user_ids)
    history: list[dict[str, Any]] = []
    best_users: np.ndarray | None = None
    best_items: np.ndarray | None = None
    best_recall = -1.0
    best_validation_loss: float | None = None
    best_epoch = 0
    stale_epochs = 0
    update_interval = max(1, epochs // 20)
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        negative_items = train_sampler.sample(data.train_pairs[:, 0], rng)
        eligible = np.flatnonzero(negative_items >= 0)
        if not len(eligible):
            raise ValueError(
                "BPR popularity sampler found no train pair with an unobserved catalog item"
            )
        order = rng.permutation(eligible)
        epoch_loss = 0.0
        seen_pairs = 0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            user_batch = torch.as_tensor(
                data.train_pairs[batch, 0], dtype=torch.long, device=device
            )
            positive_batch = torch.as_tensor(
                data.train_pairs[batch, 1], dtype=torch.long, device=device
            )
            negative_batch = torch.as_tensor(
                negative_items[batch], dtype=torch.long, device=device
            )
            weight_batch = torch.as_tensor(
                normalized_weights[batch], dtype=torch.float32, device=device
            )
            user_vectors = users(user_batch)
            positive_vectors = items(positive_batch)
            negative_vectors = items(negative_batch)
            differences = (user_vectors * (positive_vectors - negative_vectors)).sum(dim=-1)
            ranking_loss = (torch.nn.functional.softplus(-differences) * weight_batch).mean()
            penalty = regularization * (
                user_vectors.square().sum(-1)
                + positive_vectors.square().sum(-1)
                + negative_vectors.square().sum(-1)
            ).mean()
            loss = ranking_loss + penalty
            if not bool(torch.isfinite(loss)):
                raise ValueError(f"non-finite BPR training loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(batch)
            seen_pairs += len(batch)

        user_factors = users.weight.detach().cpu().numpy().copy()
        item_factors = items.weight.detach().cpu().numpy().copy()
        ranked, _ = rank_factor_candidates(
            warm_user_ids,
            warm_user_indices,
            user_factors,
            data.item_ids,
            item_factors,
            k=max(BPR_VALIDATION_K, 500),
        )
        validation_recall_at_50 = validation_recall_at_k(
            ranked,
            data.item_ids,
            validation_truth,
            warm_user_ids,
            BPR_VALIDATION_K,
        )
        validation_recall_at_500 = validation_recall_at_k(
            ranked, data.item_ids, validation_truth, warm_user_ids, 500
        )
        validation_loss = _validation_pair_loss(
            user_factors,
            item_factors,
            val_pairs,
            validation_negatives,
            val_weights,
            regularization,
        )
        improved = validation_recall_at_50 > best_recall
        if validation_recall_at_50 == best_recall and validation_loss is not None:
            improved = best_validation_loss is None or validation_loss < best_validation_loss
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss / seen_pairs,
                "validation_loss": validation_loss,
                "validation_candidate_recall_at_50": validation_recall_at_50,
                "validation_candidate_recall_at_500": validation_recall_at_500,
                "selected_checkpoint": False,
                "saturated_pairs_skipped": int(len(negative_items) - len(eligible)),
            }
        )
        if improved:
            best_recall = validation_recall_at_50
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_users = user_factors
            best_items = item_factors
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch % update_interval == 0 or epoch == epochs:
            progress.update(
                epoch,
                epochs,
                f"BPR epochs; best validation Recall@50={best_recall:.6f}",
            )
        if epoch >= min_epochs and stale_epochs >= patience:
            progress.update(
                epoch,
                epochs,
                f"BPR early stopping; best validation Recall@50={best_recall:.6f}",
            )
            progress.detail(
                f"BPR early stopping at epoch {epoch}; best epoch={best_epoch}, "
                f"Recall@50={best_recall:.6f}"
            )
            break

    if best_users is None or best_items is None:
        raise RuntimeError("BPR did not produce a validation-selected checkpoint")
    for record in history:
        record["selected_checkpoint"] = record["epoch"] == best_epoch
    progress.detail(
        f"Selected BPR epoch {best_epoch}; validation Recall@50={best_recall:.6f}, "
        f"validation loss={best_validation_loss}; "
        f"fit wall time={time.perf_counter() - started:.1f}s"
    )
    peak_cuda_memory_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    return (
        best_users,
        best_items,
        history,
        best_epoch,
        device.type,
        peak_cuda_memory_bytes,
    )


def _write_embeddings(
    path: Path,
    entity_column: str,
    entity_ids: np.ndarray,
    factors: np.ndarray,
) -> None:
    columns = [f"factor_{index:03d}" for index in range(factors.shape[1])]
    frame = pd.DataFrame(factors, columns=columns)
    frame.insert(0, entity_column, entity_ids)
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.9g")


def _environment(device: str) -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__,
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def run_retrieval(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int = 42,
    device: str = "auto",
    factors: int = FACTORS,
    als_iterations: int = 256,
    als_regularization: float = ALS_REGULARIZATION,
    bpr_epochs: int = BPR_MAX_EPOCHS,
    bpr_min_epochs: int = BPR_MIN_EPOCHS,
    bpr_patience: int = BPR_PATIENCE,
    bpr_batch_size: int = BPR_BATCH_SIZE,
    bpr_negative_sampler: str = "popularity",
) -> Path:
    """Fit both retrievers and atomically publish validation retrieval artifacts."""
    if split_config not in {"80-10-10", "70-10-20"}:
        raise ValueError("split_config must be 80-10-10 or 70-10-20")
    if factors < 1 or seed < 0:
        raise ValueError("factors must be positive and seed must be non-negative")
    if als_iterations < 1:
        raise ValueError("ALS iterations must be at least 1")
    if (
        bpr_epochs < 1
        or bpr_min_epochs < 1
        or bpr_min_epochs > bpr_epochs
        or bpr_patience < 1
        or bpr_batch_size < 1
    ):
        raise ValueError(
            "BPR settings must satisfy 1 <= min_epochs <= epochs, with positive "
            "patience and batch_size"
        )
    if als_regularization <= 0 or BPR_REGULARIZATION <= 0:
        raise ValueError("ALS and BPR regularization values must be positive")
    if bpr_negative_sampler not in {"uniform", "popularity"}:
        raise ValueError("bpr_negative_sampler must be 'uniform' or 'popularity'")
    resolved_device = _resolve_device(device).type
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")

    run_dir = Path(processed_root) / run_id
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"preprocessing manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != "retailrocket" or manifest.get("run_id") != run_id:
        raise ValueError("run manifest dataset/run_id does not match the requested run")
    if manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION:
        raise ValueError("preprocessing artifact stage version is incompatible")
    split_dir = run_dir / f"split_{split_config}"
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    for input_path in (train_path, validation_path):
        if not input_path.is_file():
            raise FileNotFoundError(f"required split input not found: {input_path}")

    retrieve_root = split_dir / "retrieve"
    output_dir = retrieve_root / f"seed_{seed}"
    input_hashes = {
        "train.csv": sha256_file(train_path),
        "validation.csv": sha256_file(validation_path),
        "preprocessing_manifest.json": sha256_file(manifest_path),
    }
    expected_model_parameters = {
        "factors": factors,
        "event_weights": EVENT_WEIGHTS,
        "als": {
            "iterations": als_iterations,
            "regularization": als_regularization,
            "alpha": ALS_ALPHA,
            "num_threads": 1,
            "solver": "numpy.linalg.solve",
            "confidence": "1 + alpha * summed_weighted_user_item_interaction",
            "confidence_matrix": "implicit feedback C_ui = 1 + alpha * r_ui",
        },
        "bpr": {
            "max_epochs": bpr_epochs,
            "min_epochs": bpr_min_epochs,
            "patience": bpr_patience,
            "regularization": BPR_REGULARIZATION,
            "optimizer": "Adam",
            "learning_rate": BPR_LEARNING_RATE,
            "batch_size": bpr_batch_size,
            "negative_sampling": f"{bpr_negative_sampler}_excluding_train_history",
            "validation_selection_k": BPR_VALIDATION_K,
            "loss": "behavior-weighted pairwise softplus",
        },
        "candidate_k_values": list(CANDIDATE_K_VALUES),
        "source_candidate_k": max(CANDIDATE_K_VALUES),
        "default_union_k": 500,
        "candidate_tie_break": "score_desc,item_id_asc",
    }
    if output_dir.exists():
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage="Retrieve",
            expected_fields={
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "retrieve",
                "stage_version": RETRIEVE_STAGE_VERSION,
                "training_inputs": {"sha256": input_hashes},
                "model_parameters": expected_model_parameters,
                "environment": _environment(resolved_device),
            },
        ):
            raise RuntimeError("Retrieve output unexpectedly disappeared")
        print(f"Reusing verified Retrieve artifacts: {output_dir}")
        return output_dir
    retrieve_root.mkdir(parents=True, exist_ok=True)

    progress = ProgressReporter(total_steps=7)
    with progress.task("Load train/validation inputs and build weighted matrices"):
        train = pd.read_csv(train_path, usecols=list(TRAIN_COLUMNS))
        validation = pd.read_csv(validation_path, usecols=list(TRAIN_COLUMNS))
        _validate_events(train, "train.csv")
        _validate_events(validation, "validation.csv")
        validation_truth = _positive_truth(validation)
        if not validation_truth:
            raise ValueError("validation.csv contains no addtocart/transaction positives")
        training_data = _build_training_data(train)
        progress.detail(
            f"Train rows={len(train):,}, unique pairs={len(training_data.train_pairs):,}, "
            f"users={len(training_data.user_ids):,}, items={len(training_data.item_ids):,}; "
            f"validation positive users={len(validation_truth):,}"
        )

    started = time.perf_counter()
    with progress.task("Fit continuous ALS trajectory and select validation checkpoint"):
        als_user_factors, als_item_factors, als_history, als_selected_iteration = _fit_als(
            training_data,
            validation_truth,
            seed,
            factors,
            als_iterations,
            als_regularization,
            progress,
        )
    als_wall_seconds = time.perf_counter() - started

    started = time.perf_counter()
    with progress.task("Train weighted BPR and apply validation early stopping"):
        (
            bpr_user_factors,
            bpr_item_factors,
            bpr_history,
            bpr_selected_epoch,
            resolved_device,
            peak_cuda_memory_bytes,
        ) = _fit_bpr(
            training_data,
            validation,
            validation_truth,
            seed,
            factors,
            bpr_epochs,
            bpr_min_epochs,
            bpr_patience,
            BPR_REGULARIZATION,
            BPR_LEARNING_RATE,
            bpr_batch_size,
            device,
            progress,
            bpr_negative_sampler,
        )
    bpr_wall_seconds = time.perf_counter() - started

    temp_path = Path(
        tempfile.mkdtemp(prefix=f".seed_{seed}.", dir=str(retrieve_root))
    )
    try:
        train_user_set = set(map(int, training_data.user_ids))
        warm_validation_users = sum(
            user_id in train_user_set for user_id in validation_truth
        )
        candidate_batch_total = max(
            1, 2 * ((warm_validation_users + 127) // 128)
        )
        candidate_batch_current = 0

        def candidate_progress(model_name: str, current: int, total: int) -> None:
            nonlocal candidate_batch_current
            candidate_batch_current += 1
            progress.update(
                candidate_batch_current,
                candidate_batch_total,
                f"Scoring validation Top-1000 for {model_name} "
                f"({current}/{total} batches)",
            )

        with progress.task("Generate validation candidates, union, coverage, and Jaccard"):
            started = time.perf_counter()
            build_candidate_artifacts(
                temp_path,
                dataset="retailrocket",
                run_id=run_id,
                split_config=split_config,
                seed=seed,
                validation_truth=validation_truth,
                user_ids=training_data.user_ids,
                user_factors_by_model={
                    "ALS": als_user_factors,
                    "BPR": bpr_user_factors,
                },
                item_ids=training_data.item_ids,
                item_factors_by_model={
                    "ALS": als_item_factors,
                    "BPR": bpr_item_factors,
                },
                on_batch=candidate_progress,
            )
            candidate_wall_seconds = time.perf_counter() - started
            progress.detail(
                f"Validation candidate files written for {len(validation_truth):,} positive users; "
                f"Top-K settings={','.join(map(str, CANDIDATE_K_VALUES))}"
            )

        with progress.task("Write embeddings and model training histories"):
            embedding_specs = (
                ("als_user_embeddings.csv", "user_id", training_data.user_ids, als_user_factors),
                ("als_item_embeddings.csv", "item_id", training_data.item_ids, als_item_factors),
                ("bpr_user_embeddings.csv", "user_id", training_data.user_ids, bpr_user_factors),
                ("bpr_item_embeddings.csv", "item_id", training_data.item_ids, bpr_item_factors),
            )
            for index, (filename, entity_column, entity_ids, factors_matrix) in enumerate(
                embedding_specs, start=1
            ):
                progress.update(index, len(embedding_specs) + 2, f"Writing {filename}")
                _write_embeddings(
                    temp_path / filename, entity_column, entity_ids, factors_matrix
                )
            pd.DataFrame.from_records(als_history).to_csv(
                temp_path / "als_training_history.csv",
                index=False,
                lineterminator="\n",
                float_format="%.9g",
            )
            progress.update(5, 6, "Writing als_training_history.csv")
            pd.DataFrame.from_records(bpr_history).to_csv(
                temp_path / "bpr_training_history.csv",
                index=False,
                lineterminator="\n",
                float_format="%.9g",
            )
            progress.update(6, 6, "Writing bpr_training_history.csv")

        with progress.task("Hash inputs/code/artifacts and write model configuration"):
            code_dir = Path(__file__).resolve().parent
            code_hash = sha256_code(code_dir)
            artifact_paths = sorted(
                path for path in temp_path.rglob("*") if path.is_file()
            )
            artifact_hashes: dict[str, str] = {}
            for index, path in enumerate(artifact_paths, start=1):
                relative_path = str(path.relative_to(temp_path))
                progress.update(
                    index,
                    len(artifact_paths),
                    f"Hashing {relative_path}",
                )
                artifact_hashes[relative_path] = sha256_file(path)

            elapsed = datetime.now(timezone.utc).isoformat()
            config = {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "retrieve",
                "stage_version": RETRIEVE_STAGE_VERSION,
                "evaluation_scope": "validation_positive_users",
                "training_inputs": {
                    "train_path": str(train_path),
                    "validation_path": str(validation_path),
                    "sha256": input_hashes,
                },
                "model_parameters": {
                    "factors": factors,
                    "event_weights": EVENT_WEIGHTS,
                    "time_decay": {
                        "enabled": True,
                        "half_life_days": HALF_LIFE_DAYS,
                        "reference_timestamp": int(train["timestamp"].max()),
                    },
                    "als": {
                        "iterations": als_iterations,
                        "checkpoint_iterations": [entry["iteration"] for entry in als_history],
                        "selected_iteration": als_selected_iteration,
                        "regularization": als_regularization,
                        "alpha": ALS_ALPHA,
                        "confidence": "1 + alpha * summed_weighted_user_item_interaction",
                        "num_threads": 1,
                        "solver": "numpy.linalg.solve",
                        "confidence_matrix": "implicit feedback C_ui = 1 + alpha * r_ui",
                    },
                    "bpr": {
                        "max_epochs": bpr_epochs,
                        "min_epochs": bpr_min_epochs,
                        "patience": bpr_patience,
                        "selected_epoch": bpr_selected_epoch,
                        "regularization": BPR_REGULARIZATION,
                        "optimizer": "Adam",
                        "learning_rate": BPR_LEARNING_RATE,
                        "batch_size": bpr_batch_size,
                        "negative_sampling": (
                            f"{bpr_negative_sampler}_excluding_train_history"
                        ),
                        "validation_selection_k": BPR_VALIDATION_K,
                        "loss": "behavior-weighted pairwise softplus",
                    },
                    "candidate_k_values": list(CANDIDATE_K_VALUES),
                    "source_candidate_k": max(CANDIDATE_K_VALUES),
                    "default_union_k": 500,
                    "candidate_tie_break": "score_desc,item_id_asc",
                },
                "selection": {
                    "als_metric": "validation all-user Candidate Recall@500; ties choose earliest iteration",
                    "bpr_metric": (
                        f"validation all-user Candidate Recall@{BPR_VALIDATION_K}; "
                        "ties choose lower validation pairwise loss"
                    ),
                    "test_used_for_selection": False,
                },
                "environment": _environment(resolved_device),
                "timing_seconds": {
                    "als_fit_and_checkpoint_selection": als_wall_seconds,
                    "bpr_fit_and_early_stopping": bpr_wall_seconds,
                    "validation_candidate_analysis_and_csv": candidate_wall_seconds,
                },
                "peak_cuda_memory_bytes": peak_cuda_memory_bytes,
                "created_at_utc": elapsed,
                "code_sha256": code_hash,
                "artifacts": artifact_hashes,
            }
            (temp_path / "model_config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        with progress.task("Publish immutable retrieve output directory"):
            _publish_run_directory(temp_path, output_dir, progress)
    finally:
        if temp_path.exists():
            shutil.rmtree(temp_path, ignore_errors=True)

    return output_dir
