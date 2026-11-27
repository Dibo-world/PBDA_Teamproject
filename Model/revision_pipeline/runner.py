"""End-to-end Python orchestrator for the base revision pipeline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

if __package__:
    from .artifacts import build_run_reports, verify_and_finalize_run
    from .category_ablation import run_category_ablation
    from .evaluation import run_final_test_evaluation
    from .inventory import run_inventory_evaluation
    from .model_comparison import _read_json, run_model_comparison
    from .plotting import generate_run_figures
    from .preprocessing import preprocess_retailrocket, sha256_code
    from .rank import GRAPH_VARIANTS, LOSS_CONFIGS, run_rank_training
    from .retrieve import run_retrieval
else:
    from artifacts import build_run_reports, verify_and_finalize_run
    from category_ablation import run_category_ablation
    from evaluation import run_final_test_evaluation
    from inventory import run_inventory_evaluation
    from model_comparison import _read_json, run_model_comparison
    from plotting import generate_run_figures
    from preprocessing import preprocess_retailrocket, sha256_code
    from rank import GRAPH_VARIANTS, LOSS_CONFIGS, run_rank_training
    from retrieve import run_retrieval


RUNNER_STAGE_VERSION = 1
DEFAULT_PIPELINE_CONFIG_PATH = (
    Path(__file__).resolve().parent / "pipeline_config.json"
)
VALID_SPLIT_CONFIGS = ("80-10-10", "70-10-20")
REQUIRED_CONFIG_KEYS = (
    "k_core",
    "split_configs",
    "seeds",
    "retrieve",
    "rank",
    "inventory",
)


def load_pipeline_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load and validate pipeline_config.json parameters."""
    path = (
        Path(config_path)
        if config_path is not None
        else DEFAULT_PIPELINE_CONFIG_PATH
    )
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {path}")
    config = _read_json(path)
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(
            f"Pipeline config is missing required keys: {', '.join(missing)}"
        )
    if int(config["k_core"]) < 1:
        raise ValueError("Pipeline config k_core must be at least 1")
    for split_cfg in config["split_configs"]:
        if split_cfg not in VALID_SPLIT_CONFIGS:
            raise ValueError(
                f"Pipeline config has unsupported split_config: {split_cfg}"
            )
    if not config["seeds"] or any(int(seed) < 0 for seed in config["seeds"]):
        raise ValueError("Pipeline config seeds must be non-empty non-negative ints")
    return config


def _append_command_log(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(line)


def _write_or_verify_run_config(
    run_dir: Path, expected_config: dict[str, Any]
) -> Path:
    config_path = run_dir / "run_config.json"
    comparable_keys = (
        "dataset",
        "run_id",
        "experiment_phase",
        "stage_version",
        "split_configs",
        "seeds",
        "device",
        "pipeline_parameters",
    )
    if config_path.is_file():
        existing = _read_json(config_path)
        mismatches = [
            key
            for key in comparable_keys
            if existing.get(key) != expected_config.get(key)
        ]
        if mismatches:
            raise FileExistsError(
                f"run_config.json already exists with mismatched settings "
                f"({', '.join(mismatches)}); preserving existing run: {config_path}"
            )
        return config_path

    fd, tmp_name = tempfile.mkstemp(
        prefix=".run_config.", suffix=".json", dir=str(run_dir)
    )
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        tmp_path.write_text(
            json.dumps(expected_config, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, config_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return config_path


def _verify_tuned_baseline_gate(
    processed_root: Path, run_id: str, baseline_run_id: str | None
) -> None:
    if not baseline_run_id or not baseline_run_id.strip():
        raise ValueError(
            "--baseline-run-id is required when running --phase tuned"
        )
    if Path(baseline_run_id).name != baseline_run_id or baseline_run_id in {
        "",
        ".",
        "..",
    }:
        raise ValueError("baseline_run_id must be a single safe directory name")
    if baseline_run_id == run_id:
        raise ValueError("tuned run_id must differ from baseline_run_id")

    baseline_dir = processed_root / baseline_run_id
    manifest_path = baseline_dir / "manifest.json"
    complete_path = baseline_dir / "complete.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Baseline run manifest not found: {manifest_path}"
        )
    if not complete_path.is_file():
        raise FileNotFoundError(
            f"Base phase must complete before tuned phase; missing {complete_path}"
        )
    complete_data = _read_json(complete_path)
    if complete_data.get("complete") is not True or complete_data.get("run_id") != baseline_run_id:
        raise ValueError(
            f"Baseline complete.json is incomplete or mismatched: {complete_path}"
        )


def run_all_pipeline(
    raw_dir: Path,
    processed_root: Path,
    run_id: str,
    *,
    phase: str = "base",
    baseline_run_id: str | None = None,
    split_configs: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    device: str = "auto",
    config_path: Path | None = None,
    missing_seeds_reason: str | None = None,
    skip_verify: bool = False,
    skip_figures: bool = False,
    cli_argv: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Orchestrate the full base-phase revision pipeline with reuse and logging."""
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    if phase not in {"base", "tuned"}:
        raise ValueError("phase must be 'base' or 'tuned'")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")

    raw_dir = Path(raw_dir)
    processed_root = Path(processed_root)

    if phase == "tuned":
        _verify_tuned_baseline_gate(processed_root, run_id, baseline_run_id)
        raise NotImplementedError(
            "OFAT hyperparameter tuning (--phase tuned) is deferred until after the base phase run completes."
        )

    config = load_pipeline_config(config_path)
    selected_splits = (
        tuple(split_configs)
        if split_configs is not None
        else tuple(config["split_configs"])
    )
    if not selected_splits or len(selected_splits) != len(set(selected_splits)):
        raise ValueError("split_configs must be non-empty and contain no duplicates")
    for split_cfg in selected_splits:
        if split_cfg not in VALID_SPLIT_CONFIGS:
            raise ValueError(f"Unsupported split_config: {split_cfg}")

    selected_seeds = (
        tuple(int(s) for s in seeds)
        if seeds is not None
        else tuple(int(s) for s in config["seeds"])
    )
    if not selected_seeds or len(selected_seeds) != len(set(selected_seeds)):
        raise ValueError("seeds must be non-empty and contain no duplicates")
    if any(seed < 0 for seed in selected_seeds):
        raise ValueError("seeds must contain non-negative integers")

    k_core = int(config["k_core"])
    ret_cfg = config["retrieve"]
    rank_cfg = config["rank"]
    inv_cfg = config["inventory"]

    run_dir = processed_root / run_id
    commands_log_path = run_dir / "commands.jsonl"
    pipeline_started = time.perf_counter()
    stage_records: list[dict[str, Any]] = []
    argv_list = list(cli_argv) if cli_argv is not None else []

    def _run_stage(
        stage: str,
        split_config: str | None,
        seed: int | None,
        sentinels: Sequence[Path],
        fn: Callable[[], Any],
    ) -> Any:
        was_present = bool(sentinels) and all(path.exists() for path in sentinels)
        stage_started = time.perf_counter()
        started_utc = datetime.now(timezone.utc).isoformat()
        try:
            result = fn()
        except Exception as exc:
            elapsed = time.perf_counter() - stage_started
            record = {
                "timestamp_utc": started_utc,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "run_id": run_id,
                "phase": phase,
                "stage": stage,
                "split_config": split_config,
                "seed": seed,
                "status": "failed",
                "elapsed_seconds": round(elapsed, 4),
                "output_path": None,
                "error": str(exc),
                "cli_argv": argv_list,
            }
            stage_records.append(record)
            if run_dir.is_dir():
                _append_command_log(commands_log_path, record)
            raise
        elapsed = time.perf_counter() - stage_started
        status = "reused" if was_present else "completed"
        if isinstance(result, list):
            output_str = ";".join(str(item) for item in result)
        else:
            output_str = str(result)
        record = {
            "timestamp_utc": started_utc,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "phase": phase,
            "stage": stage,
            "split_config": split_config,
            "seed": seed,
            "status": status,
            "elapsed_seconds": round(elapsed, 4),
            "output_path": output_str,
            "error": None,
            "cli_argv": argv_list,
        }
        stage_records.append(record)
        _append_command_log(commands_log_path, record)
        return result

    # 1. Preprocess (writes run_dir/manifest.json)
    prep_was_present = (run_dir / "manifest.json").exists()
    prep_started = time.perf_counter()
    prep_started_utc = datetime.now(timezone.utc).isoformat()
    preprocess_retailrocket(
        raw_dir,
        processed_root,
        run_id=run_id,
        k_core=k_core,
    )
    prep_elapsed = time.perf_counter() - prep_started

    expected_run_config = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "experiment_phase": phase,
        "stage_version": RUNNER_STAGE_VERSION,
        "split_configs": list(selected_splits),
        "seeds": list(selected_seeds),
        "device": device,
        "raw_dir": str(raw_dir.resolve()),
        "processed_root": str(processed_root.resolve()),
        "pipeline_parameters": {
            "k_core": k_core,
            "retrieve": ret_cfg,
            "rank": rank_cfg,
            "inventory": inv_cfg,
        },
        "cli_argv": argv_list,
        "code_sha256": sha256_code(Path(__file__).resolve().parent),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    run_config_path = _write_or_verify_run_config(run_dir, expected_run_config)
    prep_record = {
        "timestamp_utc": prep_started_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "phase": phase,
        "stage": "preprocess",
        "split_config": None,
        "seed": None,
        "status": "reused" if prep_was_present else "completed",
        "elapsed_seconds": round(prep_elapsed, 4),
        "output_path": str(run_dir),
        "error": None,
        "cli_argv": argv_list,
    }
    stage_records.append(prep_record)
    _append_command_log(commands_log_path, prep_record)

    # 2. Per-split and per-seed stages in Section 9.5 order
    for split_config in selected_splits:
        split_dir = run_dir / f"split_{split_config}"
        for seed in selected_seeds:
            _run_stage(
                "retrieve",
                split_config,
                seed,
                [split_dir / "retrieve" / f"seed_{seed}" / "model_config.json"],
                lambda sc=split_config, sd=seed: run_retrieval(
                    processed_root,
                    run_id,
                    sc,
                    seed=sd,
                    device=device,
                    factors=int(ret_cfg["factors"]),
                    als_iterations=int(ret_cfg["als_iterations"]),
                    bpr_epochs=int(ret_cfg["bpr_epochs"]),
                    bpr_min_epochs=int(ret_cfg["bpr_min_epochs"]),
                    bpr_patience=int(ret_cfg["bpr_patience"]),
                    bpr_batch_size=int(ret_cfg["bpr_batch_size"]),
                    bpr_negative_sampler=str(ret_cfg["bpr_negative_sampler"]),
                ),
            )
            _run_stage(
                "rank-train",
                split_config,
                seed,
                [
                    split_dir
                    / "rank"
                    / loss_name
                    / graph_variant
                    / f"seed_{seed}"
                    / "model_config.json"
                    for loss_name in LOSS_CONFIGS
                    for graph_variant in GRAPH_VARIANTS
                ],
                lambda sc=split_config, sd=seed: run_rank_training(
                    processed_root,
                    run_id,
                    sc,
                    seed=sd,
                    embedding_dim=int(rank_cfg["embedding_dim"]),
                    layers=int(rank_cfg["layers"]),
                    edge_dropout=float(rank_cfg["edge_dropout"]),
                    learning_rate=float(rank_cfg["learning_rate"]),
                    batch_size=int(rank_cfg["batch_size"]),
                    max_epochs=int(rank_cfg["max_epochs"]),
                    min_epochs=int(rank_cfg["min_epochs"]),
                    patience=int(rank_cfg["patience"]),
                    device=device,
                ),
            )
            _run_stage(
                "category-ablation",
                split_config,
                seed,
                [
                    split_dir
                    / "category_ablation"
                    / f"seed_{seed}"
                    / "model_config.json"
                ],
                lambda sc=split_config, sd=seed: run_category_ablation(
                    processed_root, run_id, sc, seed=sd
                ),
            )
            _run_stage(
                "model-compare",
                split_config,
                seed,
                [
                    split_dir
                    / "model_comparison"
                    / f"seed_{seed}"
                    / "model_config.json"
                ],
                lambda sc=split_config, sd=seed: run_model_comparison(
                    processed_root, run_id, sc, seed=sd
                ),
            )
            _run_stage(
                "inventory-eval",
                split_config,
                seed,
                [split_dir / "inventory" / f"seed_{seed}" / "model_config.json"],
                lambda sc=split_config, sd=seed: run_inventory_evaluation(
                    processed_root,
                    run_id,
                    sc,
                    seed=sd,
                    test_gamma=float(inv_cfg["test_gamma"]),
                ),
            )
            _run_stage(
                "final-test",
                split_config,
                seed,
                [split_dir / "final_test" / f"seed_{seed}" / "model_config.json"],
                lambda sc=split_config, sd=seed: run_final_test_evaluation(
                    processed_root, run_id, sc, seed=sd
                ),
            )

    # 3. Run-level reporting, plotting, and completion gate
    reports_dir = _run_stage(
        "report",
        None,
        None,
        [run_dir / "reports" / "report_config.json"],
        lambda: build_run_reports(
            processed_root,
            run_id,
            split_configs=list(selected_splits),
            seeds=list(selected_seeds),
        ),
    )

    figures_dir: Path | None = None
    if not skip_figures:
        figures_dir = _run_stage(
            "figures",
            None,
            None,
            [run_dir / "figures" / "figure_manifest.json"],
            lambda: generate_run_figures(processed_root, run_id),
        )

    complete_path: Path | None = None
    if not skip_verify:
        complete_path = _run_stage(
            "verify",
            None,
            None,
            [run_dir / "complete.json"],
            lambda: verify_and_finalize_run(
                processed_root,
                run_id,
                split_configs=list(selected_splits),
                seeds=list(selected_seeds),
                missing_seeds_reason=missing_seeds_reason,
                generate_figures=not skip_figures,
            ),
        )

    total_elapsed = time.perf_counter() - pipeline_started
    return {
        "run_id": run_id,
        "phase": phase,
        "run_dir": run_dir,
        "run_config_path": run_config_path,
        "commands_log_path": commands_log_path,
        "reports_dir": reports_dir,
        "figures_dir": figures_dir,
        "complete_path": complete_path,
        "total_elapsed_seconds": total_elapsed,
        "stage_records": stage_records,
    }
