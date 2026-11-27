"""Run-level verification, multi-seed aggregation, paper tables, and complete gate."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import torch

if __package__:
    from .category_ablation import CATEGORY_ABLATION_STAGE_VERSION
    from .evaluation import FINAL_TEST_STAGE_VERSION, K_VALUES, MODEL_NAMES, PROTOCOLS
    from .inventory import INVENTORY_STAGE_VERSION
    from .model_comparison import MODEL_COMPARISON_STAGE_VERSION, _read_json
    from .preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from .progress import ProgressReporter
    from .rank import GRAPH_VARIANTS, LOSS_CONFIGS, RANK_STAGE_VERSION
    from .retrieve import RETRIEVE_STAGE_VERSION
else:
    from category_ablation import CATEGORY_ABLATION_STAGE_VERSION
    from evaluation import FINAL_TEST_STAGE_VERSION, K_VALUES, MODEL_NAMES, PROTOCOLS
    from inventory import INVENTORY_STAGE_VERSION
    from model_comparison import MODEL_COMPARISON_STAGE_VERSION, _read_json
    from preprocessing import (
        PREPROCESS_STAGE_VERSION,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from progress import ProgressReporter
    from rank import GRAPH_VARIANTS, LOSS_CONFIGS, RANK_STAGE_VERSION
    from retrieve import RETRIEVE_STAGE_VERSION


REPORT_STAGE_VERSION = 1
EXPECTED_SPLITS = ("80-10-10", "70-10-20")
EXPECTED_SEEDS = (42, 43, 44)
SUMMARY_METRICS = (
    "ndcg",
    "recall",
    "precision",
    "hit_ratio",
    "mrr",
    "map",
    "coverage",
    "candidate_recall",
)
INVENTORY_METRICS = ("ndcg", "recall", "precision", "hit_ratio")
PRIMARY_K = 50
FORBIDDEN_IF_MARKERS = (
    "isolationforest",
    "isolation_forest",
    "use_if",
    "anomaly_score",
    "if_audit",
)


def _contains_if_marker(value: Any) -> str | None:
    if isinstance(value, dict):
        for key, item in value.items():
            key_lower = str(key).lower()
            for marker in FORBIDDEN_IF_MARKERS:
                if marker in key_lower:
                    return f"key:{key}"
            found = _contains_if_marker(item)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _contains_if_marker(item)
            if found is not None:
                return found
    elif isinstance(value, str):
        text_lower = value.lower()
        for marker in FORBIDDEN_IF_MARKERS:
            if marker in text_lower:
                return f"value:{value}"
    return None


def _verify_stage_artifacts(
    stage_dir: Path,
    config_filename: str,
    stage_label: str,
    expected_version: int,
    expected_identity: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    config_path = stage_dir / config_filename
    if not config_path.is_file():
        raise FileNotFoundError(f"{stage_label} config not found: {config_path}")
    config = _read_json(config_path)
    config.setdefault("stage_version", 1)
    if config.get("stage_version") != expected_version:
        raise ValueError(
            f"{stage_label} stage_version mismatch in {config_path}: "
            f"{config.get('stage_version')} != {expected_version}"
        )
    for key, expected_val in expected_identity.items():
        if config.get(key) != expected_val:
            raise ValueError(
                f"{stage_label} {key} mismatch in {config_path}: "
                f"{config.get(key)!r} != {expected_val!r}"
            )
    artifacts = config.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(f"{stage_label} missing artifact hashes: {config_path}")
    for relative_name, expected_hash in artifacts.items():
        rel_path = Path(relative_name)
        if (
            rel_path.is_absolute()
            or not rel_path.parts
            or any(part in {".", ".."} for part in rel_path.parts)
        ):
            raise ValueError(f"{stage_label} unsafe artifact path: {relative_name}")
        artifact_path = stage_dir / rel_path
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"{stage_label} artifact missing: {artifact_path}"
            )
        if not isinstance(expected_hash, str) or sha256_file(artifact_path) != expected_hash:
            raise ValueError(
                f"{stage_label} artifact hash mismatch: {artifact_path}"
            )
    return config, sha256_file(config_path)


def verify_run_stages(
    processed_root: Path,
    run_id: str,
    *,
    split_configs: tuple[str, ...] | list[str] | None = None,
    seeds: tuple[int, ...] | list[int] | None = None,
) -> dict[str, Any]:
    """Verify upstream stage hashes, non-leakage rules, and IF absence for a run."""
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    run_dir = Path(processed_root) / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    manifest, manifest_hash = _verify_stage_artifacts(
        run_dir,
        "manifest.json",
        "Preprocess",
        PREPROCESS_STAGE_VERSION,
        {"dataset": "retailrocket", "run_id": run_id, "phase": "preprocess"},
    )

    if split_configs is not None:
        target_splits = tuple(split_configs)
        for split_cfg in target_splits:
            if split_cfg not in EXPECTED_SPLITS:
                raise ValueError(f"Unsupported split_config: {split_cfg}")
    else:
        discovered = [
            split_cfg
            for split_cfg in EXPECTED_SPLITS
            if (run_dir / f"split_{split_cfg}").is_dir()
        ]
        if not discovered:
            raise FileNotFoundError(f"No split directories found under {run_dir}")
        target_splits = tuple(discovered)

    explicit_seeds = (
        tuple(sorted({int(seed) for seed in seeds}))
        if seeds is not None
        else None
    )
    if explicit_seeds is not None and any(s < 0 for s in explicit_seeds):
        raise ValueError("seeds must be non-negative")

    verified_pairs: list[dict[str, Any]] = []
    stage_status_rows: list[dict[str, Any]] = []
    if_findings: list[str] = []

    manifest_if = _contains_if_marker(manifest)
    if manifest_if is not None:
        if_findings.append(f"manifest.json:{manifest_if}")

    preprocess_status_path = run_dir / "stage_status.csv"
    if preprocess_status_path.is_file():
        prep_df = pd.read_csv(preprocess_status_path)
        for _, row in prep_df.iterrows():
            stage_status_rows.append(
                {
                    "stage": str(row.get("stage", "preprocess")),
                    "split_config": "",
                    "seed": "",
                    "code_hash": str(row.get("code_hash", manifest.get("code_sha256", ""))),
                    "input_hash": str(row.get("input_hash", "")),
                    "config_hash": str(row.get("config_hash", "")),
                    "status": str(row.get("status", "done")),
                    "completed_at_utc": str(
                        row.get("completed_at_utc", manifest.get("created_at_utc", ""))
                    ),
                    "artifact_hashes": manifest_hash,
                }
            )
    else:
        stage_status_rows.append(
            {
                "stage": "preprocess",
                "split_config": "",
                "seed": "",
                "code_hash": str(manifest.get("code_sha256", "")),
                "input_hash": "",
                "config_hash": "",
                "status": "done",
                "completed_at_utc": str(manifest.get("created_at_utc", "")),
                "artifact_hashes": manifest_hash,
            }
        )

    for path in run_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(run_dir)
        if rel.parts and rel.parts[0] in {"reports", "figures"}:
            continue
        if rel.name == "complete.json":
            continue
        name_lower = str(rel).lower()
        for marker in FORBIDDEN_IF_MARKERS:
            if marker in name_lower:
                if_findings.append(f"filename:{rel}")

    validation_only_selection = True
    single_locked_test = True
    protocols_separated = True
    inventory_paired_consistent = True
    all_category_ablation_done = True
    input_config_hashes: dict[str, str] = {"manifest.json": manifest_hash}

    for split_config in target_splits:
        split_dir = run_dir / f"split_{split_config}"
        final_test_root = split_dir / "final_test"
        if explicit_seeds is not None:
            split_seeds = explicit_seeds
        else:
            if not final_test_root.is_dir():
                continue
            found_seeds: list[int] = []
            for seed_dir in sorted(final_test_root.iterdir()):
                if seed_dir.is_dir() and seed_dir.name.startswith("seed_"):
                    suffix = seed_dir.name.removeprefix("seed_")
                    if suffix.isdigit():
                        found_seeds.append(int(suffix))
            split_seeds = tuple(sorted(found_seeds))

        for seed in split_seeds:
            base_identity = {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
            }

            ret_dir = split_dir / "retrieve" / f"seed_{seed}"
            ret_cfg, ret_hash = _verify_stage_artifacts(
                ret_dir,
                "model_config.json",
                f"Retrieve ({split_config}, seed={seed})",
                RETRIEVE_STAGE_VERSION,
                {**base_identity, "phase": "retrieve"},
            )
            if ret_cfg.get("selection", {}).get("test_used_for_selection") is not False:
                validation_only_selection = False
            if (m := _contains_if_marker(ret_cfg)) is not None:
                if_findings.append(f"retrieve/{split_config}/seed_{seed}:{m}")
            input_config_hashes[f"{split_config}/seed_{seed}/retrieve"] = ret_hash
            stage_status_rows.append(
                {
                    "stage": "retrieve",
                    "split_config": split_config,
                    "seed": seed,
                    "code_hash": str(ret_cfg.get("code_sha256", "")),
                    "input_hash": sha256_file(ret_dir / "model_config.json"),
                    "config_hash": ret_hash,
                    "status": "done",
                    "completed_at_utc": str(ret_cfg.get("created_at_utc", "")),
                    "artifact_hashes": json.dumps(ret_cfg["artifacts"], sort_keys=True),
                }
            )

            for loss_name in LOSS_CONFIGS:
                for graph_variant in GRAPH_VARIANTS:
                    rk_dir = (
                        split_dir / "rank" / loss_name / graph_variant / f"seed_{seed}"
                    )
                    rk_cfg, rk_hash = _verify_stage_artifacts(
                        rk_dir,
                        "model_config.json",
                        f"Rank {loss_name}/{graph_variant} ({split_config}, seed={seed})",
                        RANK_STAGE_VERSION,
                        {
                            **base_identity,
                            "phase": "rank",
                            "loss": loss_name,
                            "graph_variant": graph_variant,
                        },
                    )
                    if (
                        rk_cfg.get("selection", {}).get("test_used_for_selection")
                        is not False
                    ):
                        validation_only_selection = False
                    if (m := _contains_if_marker(rk_cfg)) is not None:
                        if_findings.append(
                            f"rank/{loss_name}/{graph_variant}/{split_config}/seed_{seed}:{m}"
                        )
                    input_config_hashes[
                        f"{split_config}/seed_{seed}/rank/{loss_name}/{graph_variant}"
                    ] = rk_hash
            stage_status_rows.append(
                {
                    "stage": "rank_train",
                    "split_config": split_config,
                    "seed": seed,
                    "code_hash": str(rk_cfg.get("code_sha256", "")),
                    "input_hash": ret_hash,
                    "config_hash": input_config_hashes[
                        f"{split_config}/seed_{seed}/rank/loss_bpr/graph_ui_item_category"
                    ],
                    "status": "done",
                    "completed_at_utc": str(rk_cfg.get("created_at_utc", "")),
                    "artifact_hashes": json.dumps(rk_cfg["artifacts"], sort_keys=True),
                }
            )

            cat_dir = split_dir / "category_ablation" / f"seed_{seed}"
            if (cat_dir / "model_config.json").is_file():
                cat_cfg, cat_hash = _verify_stage_artifacts(
                    cat_dir,
                    "model_config.json",
                    f"Category ablation ({split_config}, seed={seed})",
                    CATEGORY_ABLATION_STAGE_VERSION,
                    {**base_identity, "phase": "category_ablation"},
                )
                if (m := _contains_if_marker(cat_cfg)) is not None:
                    if_findings.append(
                        f"category_ablation/{split_config}/seed_{seed}:{m}"
                    )
                input_config_hashes[
                    f"{split_config}/seed_{seed}/category_ablation"
                ] = cat_hash
                stage_status_rows.append(
                    {
                        "stage": "category_ablation",
                        "split_config": split_config,
                        "seed": seed,
                        "code_hash": str(cat_cfg.get("code_sha256", "")),
                        "input_hash": "",
                        "config_hash": cat_hash,
                        "status": "done",
                        "completed_at_utc": "",
                        "artifact_hashes": json.dumps(
                            cat_cfg["artifacts"], sort_keys=True
                        ),
                    }
                )
            else:
                all_category_ablation_done = False
                stage_status_rows.append(
                    {
                        "stage": "category_ablation",
                        "split_config": split_config,
                        "seed": seed,
                        "code_hash": "",
                        "input_hash": "",
                        "config_hash": "",
                        "status": "missing",
                        "completed_at_utc": "",
                        "artifact_hashes": "",
                    }
                )

            mc_dir = split_dir / "model_comparison" / f"seed_{seed}"
            mc_cfg, mc_hash = _verify_stage_artifacts(
                mc_dir,
                "model_config.json",
                f"Model comparison ({split_config}, seed={seed})",
                MODEL_COMPARISON_STAGE_VERSION,
                {**base_identity, "phase": "model_comparison"},
            )
            if (
                mc_cfg.get("selection_rule", {}).get("test_used_for_selection")
                is not False
                or any(
                    mc_cfg.get("selection", {}).get(p, {}).get("test_used_for_selection")
                    is not False
                    for p in PROTOCOLS
                )
            ):
                validation_only_selection = False
            if (m := _contains_if_marker(mc_cfg)) is not None:
                if_findings.append(f"model_comparison/{split_config}/seed_{seed}:{m}")
            input_config_hashes[f"{split_config}/seed_{seed}/model_comparison"] = mc_hash
            stage_status_rows.append(
                {
                    "stage": "model_compare",
                    "split_config": split_config,
                    "seed": seed,
                    "code_hash": str(mc_cfg.get("code_sha256", "")),
                    "input_hash": ret_hash,
                    "config_hash": str(mc_cfg.get("experiment_config_sha256", mc_hash)),
                    "status": "done",
                    "completed_at_utc": str(mc_cfg.get("created_at_utc", "")),
                    "artifact_hashes": json.dumps(mc_cfg["artifacts"], sort_keys=True),
                }
            )

            inv_dir = split_dir / "inventory" / f"seed_{seed}"
            inv_cfg, inv_hash = _verify_stage_artifacts(
                inv_dir,
                "model_config.json",
                f"Inventory evaluation ({split_config}, seed={seed})",
                INVENTORY_STAGE_VERSION,
                {**base_identity, "phase": "inventory_eval"},
            )
            if (
                inv_cfg.get("selection_rule", {}).get("test_used_for_selection")
                is not False
            ):
                validation_only_selection = False
            if (m := _contains_if_marker(inv_cfg)) is not None:
                if_findings.append(f"inventory/{split_config}/seed_{seed}:{m}")
            inv_q_df = pd.read_csv(inv_dir / "inventory_query_metrics.csv")
            off_counts = (
                inv_q_df.loc[~inv_q_df["inventory_enabled"]]
                .sort_values(["scope", "k"])[["scope", "k", "query_count", "user_count"]]
                .reset_index(drop=True)
            )
            on_counts = (
                inv_q_df.loc[inv_q_df["inventory_enabled"]]
                .sort_values(["scope", "k"])[["scope", "k", "query_count", "user_count"]]
                .reset_index(drop=True)
            )
            if not off_counts.equals(on_counts) or off_counts.empty:
                inventory_paired_consistent = False
            input_config_hashes[f"{split_config}/seed_{seed}/inventory"] = inv_hash
            stage_status_rows.append(
                {
                    "stage": "inventory_eval",
                    "split_config": split_config,
                    "seed": seed,
                    "code_hash": str(inv_cfg.get("code_sha256", "")),
                    "input_hash": mc_hash,
                    "config_hash": str(
                        inv_cfg.get("experiment_config_sha256", inv_hash)
                    ),
                    "status": "done",
                    "completed_at_utc": str(inv_cfg.get("created_at_utc", "")),
                    "artifact_hashes": json.dumps(inv_cfg["artifacts"], sort_keys=True),
                }
            )

            ft_dir = split_dir / "final_test" / f"seed_{seed}"
            ft_cfg, ft_hash = _verify_stage_artifacts(
                ft_dir,
                "model_config.json",
                f"Final test ({split_config}, seed={seed})",
                FINAL_TEST_STAGE_VERSION,
                {**base_identity, "phase": "final_test"},
            )
            sel_rule = ft_cfg.get("selection_rule", {})
            if sel_rule.get("test_used_for_selection") is not False:
                validation_only_selection = False
            if sel_rule.get("test_executed_once_with_locked_selection") is not True:
                single_locked_test = False
            if (
                ft_cfg.get("evaluation_protocols", {})
                .get("event_query_level", {})
                .get("mixed_with_user_level")
                is not False
            ):
                protocols_separated = False
            exp_df = pd.read_csv(ft_dir / "experiment_metrics.csv")
            if exp_df.empty or exp_df["inventory_enabled"].any():
                protocols_separated = False
            if (m := _contains_if_marker(ft_cfg)) is not None:
                if_findings.append(f"final_test/{split_config}/seed_{seed}:{m}")
            input_config_hashes[f"{split_config}/seed_{seed}/final_test"] = ft_hash
            stage_status_rows.append(
                {
                    "stage": "final_test",
                    "split_config": split_config,
                    "seed": seed,
                    "code_hash": str(ft_cfg.get("code_sha256", "")),
                    "input_hash": inv_hash,
                    "config_hash": str(
                        ft_cfg.get("experiment_config_sha256", ft_hash)
                    ),
                    "status": "done",
                    "completed_at_utc": str(ft_cfg.get("created_at_utc", "")),
                    "artifact_hashes": json.dumps(ft_cfg["artifacts"], sort_keys=True),
                }
            )

            verified_pairs.append(
                {
                    "split_config": split_config,
                    "seed": seed,
                    "final_test_dir": ft_dir,
                    "inventory_dir": inv_dir,
                    "category_ablation_dir": cat_dir,
                    "final_test_config": ft_cfg,
                    "inventory_config": inv_cfg,
                }
            )

    if not verified_pairs:
        raise FileNotFoundError(
            f"No verified final_test outputs found for run {run_id}"
        )

    return {
        "run_dir": run_dir,
        "manifest": manifest,
        "manifest_hash": manifest_hash,
        "verified_pairs": verified_pairs,
        "verified_splits": tuple(
            dict.fromkeys(pair["split_config"] for pair in verified_pairs)
        ),
        "verified_seeds": tuple(sorted({pair["seed"] for pair in verified_pairs})),
        "stage_status_rows": stage_status_rows,
        "input_config_hashes": input_config_hashes,
        "gates": {
            "all_category_ablation_done": all_category_ablation_done,
            "validation_only_selection": validation_only_selection,
            "single_locked_test": single_locked_test,
            "protocols_separated": protocols_separated,
            "inventory_paired_consistent": inventory_paired_consistent,
            "if_absent": len(if_findings) == 0,
        },
        "if_findings": if_findings,
    }


def _compute_seed_summary(experiment_df: pd.DataFrame) -> pd.DataFrame:
    observed_seeds = sorted(map(int, experiment_df["seed"].unique()))
    seed_cols = sorted({*EXPECTED_SEEDS, *observed_seeds})
    group_cols = [
        "dataset",
        "experiment_phase",
        "split_config",
        "comparison_protocol",
        "model",
        "ablation",
        "scope",
        "inventory_enabled",
        "gamma",
        "k",
    ]
    work = experiment_df.copy()
    for col in ("loss", "graph_variant", "ablation"):
        work[col] = work[col].astype("string").fillna("").astype(str)

    rows: list[dict[str, Any]] = []
    for key_vals, group in work.groupby(group_cols, sort=True):
        key_map = dict(zip(group_cols, key_vals))
        by_seed = {
            int(row["seed"]): row for _, row in group.iterrows()
        }
        losses = sorted({v for v in group["loss"] if v})
        graph_variants = sorted({v for v in group["graph_variant"] if v})
        loss_val = ";".join(losses)
        graph_val = ";".join(graph_variants)
        config_hashes = sorted(
            {str(h) for h in group["experiment_config_sha256"].dropna().unique()}
        )
        for metric in SUMMARY_METRICS:
            values = np.asarray(
                [float(by_seed[s][metric]) for s in sorted(by_seed)],
                dtype=np.float64,
            )
            n = len(values)
            mean_val = float(values.mean()) if n else float("nan")
            std_val = float(values.std(ddof=1)) if n >= 2 else float("nan")
            if n >= 3:
                t_crit = float(stats.t.ppf(0.975, df=n - 1))
                ci_half = float(t_crit * std_val / np.sqrt(n))
            else:
                ci_half = float("nan")

            row_payload: dict[str, Any] = {
                "dataset": key_map["dataset"],
                "experiment_phase": key_map["experiment_phase"],
                "split_config": key_map["split_config"],
                "comparison_protocol": key_map["comparison_protocol"],
                "model": key_map["model"],
                "loss": loss_val,
                "graph_variant": graph_val,
                "ablation": key_map["ablation"],
                "scope": key_map["scope"],
                "inventory_enabled": key_map["inventory_enabled"],
                "gamma": key_map["gamma"],
                "k": key_map["k"],
                "metric": metric,
            }
            for s in seed_cols:
                row_payload[f"seed_{s}"] = (
                    float(by_seed[s][metric]) if s in by_seed else float("nan")
                )
            row_payload.update(
                {
                    "seed_count": n,
                    "seed_coverage": n / len(EXPECTED_SEEDS),
                    "mean": mean_val,
                    "std": std_val,
                    "ci_half_width_95": ci_half,
                    "experiment_config_sha256_values": ";".join(config_hashes),
                }
            )
            rows.append(row_payload)
    return pd.DataFrame(rows)


def _compute_paired_inventory_summary(
    inv_query_df: pd.DataFrame,
) -> pd.DataFrame:
    observed_seeds = sorted(map(int, inv_query_df["seed"].unique()))
    seed_cols = sorted({*EXPECTED_SEEDS, *observed_seeds})
    key_cols = [
        "dataset",
        "experiment_phase",
        "split_config",
        "seed",
        "scope",
        "k",
    ]
    work = inv_query_df.copy()
    for col in ("loss", "graph_variant"):
        work[col] = work[col].astype("string").fillna("").astype(str)

    off_df = work.loc[~work["inventory_enabled"]].copy()
    on_df = work.loc[work["inventory_enabled"]].copy()
    merged = off_df.merge(
        on_df,
        on=key_cols,
        suffixes=("_off", "_on"),
        validate="one_to_one",
    )
    if merged.empty:
        raise ValueError("No paired inventory off/on rows found")
    if not (
        merged["query_count_off"].equals(merged["query_count_on"])
        and merged["user_count_off"].equals(merged["user_count_on"])
        and merged["loss_off"].equals(merged["loss_on"])
        and merged["graph_variant_off"].equals(merged["graph_variant_on"])
    ):
        raise ValueError("Paired inventory off/on metadata or counts differ")

    agg_cols = [
        "dataset",
        "experiment_phase",
        "split_config",
        "scope",
        "k",
    ]
    rows: list[dict[str, Any]] = []
    for key_vals, group in merged.groupby(agg_cols, sort=True):
        key_map = dict(zip(agg_cols, key_vals))
        gamma_vals = group["gamma_on"].unique()
        gamma_val = float(gamma_vals[0])
        losses = sorted({v for v in group["loss_off"] if v})
        graph_variants = sorted({v for v in group["graph_variant_off"] if v})
        by_seed = {int(row["seed"]): row for _, row in group.iterrows()}
        for metric in INVENTORY_METRICS:
            off_vals = np.asarray(
                [float(by_seed[s][f"{metric}_off"]) for s in sorted(by_seed)],
                dtype=np.float64,
            )
            on_vals = np.asarray(
                [float(by_seed[s][f"{metric}_on"]) for s in sorted(by_seed)],
                dtype=np.float64,
            )
            deltas = on_vals - off_vals
            n = len(deltas)
            row_payload: dict[str, Any] = {
                **key_map,
                "loss": ";".join(losses),
                "graph_variant": ";".join(graph_variants),
                "metric": metric,
                "gamma": gamma_val,
            }
            for s in seed_cols:
                row_payload[f"seed_{s}_delta"] = (
                    float(by_seed[s][f"{metric}_on"] - by_seed[s][f"{metric}_off"])
                    if s in by_seed
                    else float("nan")
                )
            row_payload.update(
                {
                    "seed_count": n,
                    "seed_coverage": n / len(EXPECTED_SEEDS),
                    "off_mean": float(off_vals.mean()),
                    "on_mean": float(on_vals.mean()),
                    "delta_mean": float(deltas.mean()),
                    "delta_std": float(deltas.std(ddof=1)) if n >= 2 else float("nan"),
                }
            )
            rows.append(row_payload)
    return pd.DataFrame(rows)


def _write_environment_and_lock(temp_dir: Path) -> tuple[Path, Path]:
    distributions = sorted(
        {
            f"{dist.metadata.get('Name', dist.name)}=={dist.version}"
            for dist in importlib.metadata.distributions()
            if dist.metadata.get("Name") or getattr(dist, "name", None)
        },
        key=str.lower,
    )
    lock_path = temp_dir / "requirements.lock.txt"
    lock_path.write_text("\n".join(distributions) + "\n", encoding="utf-8")

    try:
        import matplotlib

        mpl_version: str | None = matplotlib.__version__
    except ImportError:
        mpl_version = None

    cuda_available = torch.cuda.is_available()
    env_payload = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "libraries": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "matplotlib": mpl_version,
        },
        "cuda_available": cuda_available,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "requirements_lock_sha256": sha256_file(lock_path),
    }
    env_path = temp_dir / "environment.json"
    env_path.write_text(
        json.dumps(env_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return lock_path, env_path


def build_run_reports(
    processed_root: Path,
    run_id: str,
    *,
    split_configs: tuple[str, ...] | list[str] | None = None,
    seeds: tuple[int, ...] | list[int] | None = None,
) -> Path:
    """Aggregate multi-split/multi-seed CSVs, seed summaries, and paper tables."""
    processed_root = Path(processed_root)
    verification = verify_run_stages(
        processed_root,
        run_id,
        split_configs=split_configs,
        seeds=seeds,
    )
    run_dir: Path = verification["run_dir"]
    reports_dir = run_dir / "reports"
    verified_splits = list(verification["verified_splits"])
    verified_seeds = list(verification["verified_seeds"])
    missing_seeds = [s for s in EXPECTED_SEEDS if s not in verified_seeds]

    static_expected_fields = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "phase": "report",
        "stage_version": REPORT_STAGE_VERSION,
        "split_configs": verified_splits,
        "observed_seeds": verified_seeds,
        "inputs": verification["input_config_hashes"],
    }
    if reports_dir.exists():
        if not _verify_reusable_artifact_directory(
            reports_dir,
            config_filename="report_config.json",
            stage="Run reporting",
            expected_fields=static_expected_fields,
        ):
            raise RuntimeError("Reports directory unexpectedly disappeared")
        print(f"Reusing verified Run reporting artifacts: {reports_dir}")
        return reports_dir

    progress = ProgressReporter(total_steps=4)
    pairs = verification["verified_pairs"]

    with progress.task("Collect verified per-split and per-seed results"):
        exp_frames = [
            pd.read_csv(p["final_test_dir"] / "experiment_metrics.csv") for p in pairs
        ]
        mc_frames = [
            pd.read_csv(p["final_test_dir"] / "model_comparison.csv") for p in pairs
        ]
        ablation_frames = [
            pd.read_csv(p["final_test_dir"] / "ablation_metrics.csv") for p in pairs
        ]
        cat_metrics_frames = [
            pd.read_csv(p["final_test_dir"] / "category_ablation_metrics.csv")
            for p in pairs
        ]
        cat_summary_frames = [
            pd.read_csv(p["final_test_dir"] / "category_ablation_summary.csv")
            for p in pairs
        ]
        cand_comp_frames = [
            pd.read_csv(p["final_test_dir"] / "candidate_comparison.csv")
            for p in pairs
        ]
        inv_query_frames = [
            pd.read_csv(p["inventory_dir"] / "inventory_query_metrics.csv")
            for p in pairs
        ]
        inv_val_sens_frames = [
            pd.read_csv(
                p["inventory_dir"] / "inventory_validation_sensitivity_metrics.csv"
            )
            for p in pairs
        ]
        timing_frames = [
            pd.read_csv(p["final_test_dir"] / "timing_metrics.csv") for p in pairs
        ]

        experiment_df = pd.concat(exp_frames, ignore_index=True)
        model_comparison_df = pd.concat(mc_frames, ignore_index=True)
        ablation_df = pd.concat(ablation_frames, ignore_index=True)
        cat_metrics_df = pd.concat(cat_metrics_frames, ignore_index=True)
        cat_summary_df = pd.concat(cat_summary_frames, ignore_index=True)
        cand_comp_df = pd.concat(cand_comp_frames, ignore_index=True)
        inv_query_df = pd.concat(inv_query_frames, ignore_index=True)
        inv_val_sens_df = pd.concat(inv_val_sens_frames, ignore_index=True)
        timing_df = pd.concat(timing_frames, ignore_index=True)

        prep_row = verification["stage_status_rows"][0]
        prepare_timing = pd.DataFrame(
            [
                {
                    "stage": "prepare",
                    "started_at_utc": "",
                    "finished_at_utc": prep_row["completed_at_utc"],
                    "elapsed_seconds": 0.0,
                    "device": "cpu",
                    "seed": "",
                    "split_config": "all",
                    "model": "",
                    "loss": "",
                    "ablation": "",
                }
            ]
        )
        timing_df = pd.concat([prepare_timing, timing_df], ignore_index=True)
        stage_status_df = pd.DataFrame(verification["stage_status_rows"])

    with progress.task("Compute seed summaries and paired inventory tables"):
        seed_summary_df = _compute_seed_summary(experiment_df)
        paired_inv_df = _compute_paired_inventory_summary(inv_query_df)

    with progress.task("Derive paper primary, K-curve, seed, and scope-split tables"):
        primary_cols = [
            "dataset",
            "experiment_phase",
            "split_config",
            "comparison_protocol",
            "scope",
            "inventory_enabled",
            "model",
            "metric",
            "k",
            *[f"seed_{s}" for s in sorted({*EXPECTED_SEEDS, *verified_seeds})],
            "seed_count",
            "seed_coverage",
            "mean",
            "std",
        ]
        paper_primary_df = (
            seed_summary_df.loc[seed_summary_df["k"] == PRIMARY_K, primary_cols]
            .sort_values(
                ["split_config", "comparison_protocol", "scope", "metric", "model"],
                kind="stable",
            )
            .reset_index(drop=True)
        )

        k_cols = [
            "dataset",
            "experiment_phase",
            "split_config",
            "comparison_protocol",
            "scope",
            "inventory_enabled",
            "model",
            "metric",
            "k",
            "mean",
            "std",
            "seed_count",
            "seed_coverage",
        ]
        paper_k_df = (
            seed_summary_df[k_cols]
            .sort_values(
                [
                    "split_config",
                    "comparison_protocol",
                    "scope",
                    "metric",
                    "model",
                    "k",
                ],
                kind="stable",
            )
            .reset_index(drop=True)
        )

        id_cols = [
            "dataset",
            "experiment_phase",
            "split_config",
            "comparison_protocol",
            "seed",
            "model",
            "loss",
            "graph_variant",
            "scope",
            "inventory_enabled",
            "gamma",
            "k",
        ]
        paper_seed_df = experiment_df.melt(
            id_vars=id_cols,
            value_vars=list(SUMMARY_METRICS),
            var_name="metric",
            value_name="value",
        ).sort_values(
            [
                "split_config",
                "comparison_protocol",
                "scope",
                "seed",
                "model",
                "metric",
                "k",
            ],
            kind="stable",
        ).reset_index(drop=True)

        paper_inv_query_df = (
            paired_inv_df.loc[paired_inv_df["k"] == PRIMARY_K]
            .sort_values(["split_config", "scope", "metric"], kind="stable")
            .reset_index(drop=True)
        )

        split_tables: list[tuple[str, pd.DataFrame]] = []
        for protocol in PROTOCOLS:
            for scope in ("all_users", "warm_users"):
                split_tables.append(
                    (
                        f"paper_primary_{protocol}_{scope}.csv",
                        paper_primary_df.loc[
                            (paper_primary_df["comparison_protocol"] == protocol)
                            & (paper_primary_df["scope"] == scope)
                        ].reset_index(drop=True),
                    )
                )
                split_tables.append(
                    (
                        f"paper_k_{protocol}_{scope}.csv",
                        paper_k_df.loc[
                            (paper_k_df["comparison_protocol"] == protocol)
                            & (paper_k_df["scope"] == scope)
                        ].reset_index(drop=True),
                    )
                )

    with progress.task("Write run report CSVs, environment lock, and report_config.json"):
        frames_to_write = (
            ("experiment_metrics.csv", experiment_df),
            ("model_comparison.csv", model_comparison_df),
            ("seed_summary.csv", seed_summary_df),
            ("ablation_metrics.csv", ablation_df),
            ("category_ablation_metrics.csv", cat_metrics_df),
            ("category_ablation_summary.csv", cat_summary_df),
            ("candidate_comparison.csv", cand_comp_df),
            ("inventory_query_metrics.csv", inv_query_df),
            ("inventory_validation_sensitivity_metrics.csv", inv_val_sens_df),
            ("paired_inventory_metrics.csv", paired_inv_df),
            ("timing_metrics.csv", timing_df),
            ("run_stage_status.csv", stage_status_df),
            ("paper_primary_table.csv", paper_primary_df),
            ("paper_k_heatmap_table.csv", paper_k_df),
            ("paper_seed_table.csv", paper_seed_df),
            ("paper_inventory_query_table.csv", paper_inv_query_df),
            *split_tables,
        )

        reports_dir.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(
            tempfile.mkdtemp(prefix=f".{reports_dir.name}.", dir=str(reports_dir.parent))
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
            _write_environment_and_lock(temp_dir)
            artifacts = {
                path.name: sha256_file(path)
                for path in sorted(temp_dir.iterdir())
                if path.is_file() and path.name != "report_config.json"
            }
            report_config = {
                **static_expected_fields,
                "expected_seeds": list(EXPECTED_SEEDS),
                "missing_seeds": missing_seeds,
                "seed_coverage": len(verified_seeds) / len(EXPECTED_SEEDS),
                "if_absent": verification["gates"]["if_absent"],
                "if_findings": verification["if_findings"],
                "code_sha256": sha256_code(Path(__file__).resolve().parent),
                "artifacts": artifacts,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            (temp_dir / "report_config.json").write_text(
                json.dumps(report_config, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            _publish_run_directory(temp_dir, reports_dir, progress)
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    return reports_dir


def verify_and_finalize_run(
    processed_root: Path,
    run_id: str,
    *,
    split_configs: tuple[str, ...] | list[str] = EXPECTED_SPLITS,
    seeds: tuple[int, ...] | list[int] | None = None,
    missing_seeds_reason: str | None = None,
    generate_figures: bool = True,
) -> Path:
    """Verify all Section 9.7 completion gates and atomically write complete.json."""
    processed_root = Path(processed_root)
    verification = verify_run_stages(
        processed_root,
        run_id,
        split_configs=split_configs,
        seeds=seeds,
    )
    verified_splits = tuple(verification["verified_splits"])
    verified_seeds = tuple(verification["verified_seeds"])
    missing_seeds = [s for s in EXPECTED_SEEDS if s not in verified_seeds]
    reason_clean = (
        missing_seeds_reason.strip()
        if isinstance(missing_seeds_reason, str)
        else ""
    )

    required_splits_complete = set(EXPECTED_SPLITS).issubset(set(verified_splits))
    seed_schedule_satisfied = (len(missing_seeds) == 0) or bool(reason_clean)
    early_gates = {
        "required_splits_complete": required_splits_complete,
        "seed_schedule_satisfied": seed_schedule_satisfied,
        "all_category_ablation_done": verification["gates"][
            "all_category_ablation_done"
        ],
        "validation_only_selection": verification["gates"]["validation_only_selection"],
        "single_locked_test": verification["gates"]["single_locked_test"],
        "protocols_separated": verification["gates"]["protocols_separated"],
        "inventory_paired_consistent": verification["gates"][
            "inventory_paired_consistent"
        ],
        "if_absent": verification["gates"]["if_absent"],
    }
    early_failed = [name for name, passed in early_gates.items() if not passed]
    if early_failed:
        details = []
        if not required_splits_complete:
            details.append(
                f"verified_splits={list(verified_splits)} missing={sorted(set(EXPECTED_SPLITS) - set(verified_splits))}"
            )
        if not seed_schedule_satisfied:
            details.append(
                f"missing_seeds={missing_seeds} without missing_seeds_reason"
            )
        if verification["if_findings"]:
            details.append(f"if_findings={verification['if_findings'][:5]}")
        detail_msg = f" ({'; '.join(details)})" if details else ""
        raise ValueError(
            f"Run completion gate failed for {run_id}: {', '.join(early_failed)}{detail_msg}"
        )

    reports_dir = build_run_reports(
        processed_root,
        run_id,
        split_configs=split_configs,
        seeds=seeds,
    )
    report_config_path = reports_dir / "report_config.json"
    report_config = _read_json(report_config_path)
    report_config_hash = sha256_file(report_config_path)

    run_dir: Path = verification["run_dir"]
    figures_dir = run_dir / "figures"
    figure_manifest_hash: str | None = None
    figures_done = False
    if generate_figures:
        if __package__:
            from .plotting import generate_run_figures
        else:
            from plotting import generate_run_figures
        figures_dir = generate_run_figures(processed_root, run_id)
        fig_manifest_path = figures_dir / "figure_manifest.json"
        if fig_manifest_path.is_file():
            fig_manifest = _read_json(fig_manifest_path)
            _verify_stage_artifacts(
                figures_dir,
                "figure_manifest.json",
                "Plotting",
                int(fig_manifest.get("stage_version", 1)),
                {"run_id": run_id},
            )
            figure_manifest_hash = sha256_file(fig_manifest_path)
            figures_done = True
    elif (figures_dir / "figure_manifest.json").is_file():
        fig_manifest = _read_json(figures_dir / "figure_manifest.json")
        _verify_stage_artifacts(
            figures_dir,
            "figure_manifest.json",
            "Plotting",
            int(fig_manifest.get("stage_version", 1)),
            {"run_id": run_id},
        )
        figure_manifest_hash = sha256_file(figures_dir / "figure_manifest.json")
        figures_done = True

    all_stages_done = bool(
        verification["gates"]["all_category_ablation_done"]
        and report_config_path.is_file()
        and (figures_done if generate_figures else True)
    )
    artifacts_and_figures_hashed = bool(
        report_config.get("artifacts")
        and (figure_manifest_hash is not None if generate_figures else True)
    )

    gate_checks = {
        "required_splits_complete": required_splits_complete,
        "seed_schedule_satisfied": seed_schedule_satisfied,
        "all_stages_done": all_stages_done,
        "validation_only_selection": verification["gates"]["validation_only_selection"],
        "single_locked_test": verification["gates"]["single_locked_test"],
        "protocols_separated": verification["gates"]["protocols_separated"],
        "inventory_paired_consistent": verification["gates"][
            "inventory_paired_consistent"
        ],
        "if_absent": verification["gates"]["if_absent"],
        "artifacts_and_figures_hashed": artifacts_and_figures_hashed,
    }
    failed_gates = [name for name, passed in gate_checks.items() if not passed]
    if failed_gates:
        raise ValueError(
            f"Run completion gate failed for {run_id}: {', '.join(failed_gates)}"
        )

    complete_path = run_dir / "complete.json"
    expected_complete_core = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "stage_version": REPORT_STAGE_VERSION,
        "complete": True,
        "split_configs": list(verified_splits),
        "seeds": list(verified_seeds),
        "expected_seeds": list(EXPECTED_SEEDS),
        "missing_seeds": missing_seeds,
        "missing_seeds_reason": reason_clean or None,
        "gates": gate_checks,
        "manifest_sha256": verification["manifest_hash"],
        "report_config_sha256": report_config_hash,
        "figure_manifest_sha256": figure_manifest_hash,
    }
    if complete_path.is_file():
        existing = _read_json(complete_path)
        mismatches = [
            key
            for key, expected_val in expected_complete_core.items()
            if existing.get(key) != expected_val
        ]
        if mismatches:
            raise FileExistsError(
                f"complete.json already exists with mismatched fields ({', '.join(mismatches)}); "
                f"refusing to overwrite: {complete_path}"
            )
        print(f"Reusing verified complete.json: {complete_path}")
        return complete_path

    complete_payload = {
        **expected_complete_core,
        "code_sha256": sha256_code(Path(__file__).resolve().parent),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".complete.", suffix=".json", dir=str(run_dir))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        tmp_path.write_text(
            json.dumps(complete_payload, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, complete_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return complete_path
