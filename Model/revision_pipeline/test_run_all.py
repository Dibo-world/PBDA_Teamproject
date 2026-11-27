"""Contract tests for Python run-all base-phase orchestration and tuned gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Model.revision_pipeline.preprocessing import sha256_file
from Model.revision_pipeline.runner import (
    DEFAULT_PIPELINE_CONFIG_PATH,
    load_pipeline_config,
    run_all_pipeline,
)
from Model.revision_pipeline.test_artifacts_plotting import _make_two_split_raw


def _write_fast_config(path: Path, *, factors: int = 4) -> Path:
    payload = {
        "dataset": "retailrocket",
        "experiment_phase": "base",
        "k_core": 3,
        "split_configs": ["80-10-10", "70-10-20"],
        "seeds": [42, 43, 44],
        "retrieve": {
            "factors": factors,
            "als_iterations": 2,
            "bpr_epochs": 2,
            "bpr_min_epochs": 1,
            "bpr_patience": 1,
            "bpr_batch_size": 16,
            "bpr_negative_sampler": "popularity",
        },
        "rank": {
            "embedding_dim": 4,
            "layers": 1,
            "edge_dropout": 0.1,
            "learning_rate": 0.001,
            "batch_size": 8,
            "max_epochs": 1,
            "min_epochs": 1,
            "patience": 1,
        },
        "inventory": {
            "test_gamma": 1.5,
            "validation_gammas": [0.5, 1.0, 1.5, 2.0],
        },
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_default_pipeline_config_matches_base_specification() -> None:
    cfg = load_pipeline_config(DEFAULT_PIPELINE_CONFIG_PATH)
    assert cfg["k_core"] == 3
    assert cfg["split_configs"] == ["80-10-10", "70-10-20"]
    assert cfg["seeds"] == [42, 43, 44]
    assert cfg["retrieve"]["factors"] == 128
    assert cfg["retrieve"]["als_iterations"] == 256
    assert cfg["rank"]["embedding_dim"] == 64
    assert cfg["rank"]["layers"] == 3
    assert cfg["inventory"]["test_gamma"] == 1.5


def test_run_all_base_phase_end_to_end_reuse_and_tuned_gate(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    processed_root = tmp_path / "processed"
    cfg_path = _write_fast_config(tmp_path / "fast_config.json", factors=4)
    _make_two_split_raw(raw_dir)
    run_id = "retailrocket_run_all_base_test"

    # First full base execution across both splits and all 3 seeds
    summary = run_all_pipeline(
        raw_dir,
        processed_root,
        run_id,
        phase="base",
        device="cpu",
        config_path=cfg_path,
        cli_argv=["main.py", "run-all", "--phase", "base", "--run-id", run_id],
    )
    run_dir = summary["run_dir"]
    assert (run_dir / "run_config.json").is_file()
    assert (run_dir / "commands.jsonl").is_file()
    assert (run_dir / "reports" / "report_config.json").is_file()
    assert (run_dir / "figures" / "figure_manifest.json").is_file()
    assert (run_dir / "complete.json").is_file()

    complete_hash_before = sha256_file(run_dir / "complete.json")
    log_lines_1 = [
        json.loads(line)
        for line in (run_dir / "commands.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    # 1 preprocess + (2 splits * 3 seeds * 6 stages) + 3 run-level (report, figures, verify) = 40
    assert len(log_lines_1) == 40
    assert all(entry["status"] == "completed" for entry in log_lines_1)
    assert log_lines_1[0]["stage"] == "preprocess"
    assert log_lines_1[-1]["stage"] == "verify"

    # Second run with identical config -> every stage is reused and commands.jsonl grows append-only
    run_all_pipeline(
        raw_dir,
        processed_root,
        run_id,
        phase="base",
        device="cpu",
        config_path=cfg_path,
        cli_argv=["main.py", "run-all", "--phase", "base", "--run-id", run_id],
    )
    assert sha256_file(run_dir / "complete.json") == complete_hash_before
    log_lines_2 = [
        json.loads(line)
        for line in (run_dir / "commands.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(log_lines_2) == 80
    assert all(entry["status"] == "reused" for entry in log_lines_2[40:])

    # Changed config on same run_id must be rejected without overwriting run_config.json
    changed_cfg_path = _write_fast_config(
        tmp_path / "changed_config.json", factors=8
    )
    run_config_hash_before = sha256_file(run_dir / "run_config.json")
    with pytest.raises(FileExistsError, match="run_config.json already exists"):
        run_all_pipeline(
            raw_dir,
            processed_root,
            run_id,
            phase="base",
            device="cpu",
            config_path=changed_cfg_path,
        )
    assert sha256_file(run_dir / "run_config.json") == run_config_hash_before

    # Tuned gate checks
    with pytest.raises(ValueError, match="baseline-run-id is required"):
        run_all_pipeline(
            raw_dir,
            processed_root,
            "retailrocket_tuned_test",
            phase="tuned",
        )
    with pytest.raises(ValueError, match="must differ from baseline_run_id"):
        run_all_pipeline(
            raw_dir,
            processed_root,
            run_id,
            phase="tuned",
            baseline_run_id=run_id,
        )

    incomplete_baseline = processed_root / "retailrocket_incomplete_base"
    incomplete_baseline.mkdir(parents=True)
    (incomplete_baseline / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="complete.json"):
        run_all_pipeline(
            raw_dir,
            processed_root,
            "retailrocket_tuned_test",
            phase="tuned",
            baseline_run_id="retailrocket_incomplete_base",
        )

    with pytest.raises(NotImplementedError, match="OFAT hyperparameter tuning"):
        run_all_pipeline(
            raw_dir,
            processed_root,
            "retailrocket_tuned_test",
            phase="tuned",
            baseline_run_id=run_id,
        )


def test_runner_contains_no_if_references() -> None:
    root = Path(__file__).resolve().parent
    for filename in ("runner.py", "pipeline_config.json"):
        text = (root / filename).read_text(encoding="utf-8")
        assert "IsolationForest" not in text
        assert "use_if" not in text
