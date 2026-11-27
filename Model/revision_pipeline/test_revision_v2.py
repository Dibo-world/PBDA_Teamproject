"""Contract tests for the first revision-pipeline stage."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Model.revision_pipeline.data_adapter import RetailrocketAdapter
from Model.revision_pipeline import preprocessing as preprocessing_module
from Model.revision_pipeline.preprocessing import (
    STAT_COLUMNS,
    chronological_partitions,
    iterative_k_core,
    preprocess_retailrocket,
    sha256_file,
)
from Model.revision_pipeline.progress import ProgressReporter


def make_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True)
    interactions = []
    event_id = 0
    for user_id in range(1, 4):
        for item_id in range(10, 13):
            interactions.append(
                {
                    "timestamp": 1_000 + event_id,
                    "visitorid": user_id,
                    "itemid": item_id,
                    "event": ("view", "addtocart", "transaction")[event_id % 3],
                    "transactionid": "",
                }
            )
            event_id += 1
    interactions.extend(
        [
            {**interactions[0]},
            {"timestamp": "", "visitorid": 1, "itemid": 10, "event": "view", "transactionid": ""},
            {"timestamp": 2_000, "visitorid": 1, "itemid": 10, "event": "other", "transactionid": ""},
        ]
    )
    pd.DataFrame(interactions).to_csv(raw_dir / "events.csv", index=False)
    properties = pd.DataFrame(
        [
            (900, 10, "available", "1"),
            (1_500, 10, "available", "0"),
            (900, 10, "categoryid", "77"),
            (1_500, 10, "categoryid", "78"),
        ],
        columns=["timestamp", "itemid", "property", "value"],
    )
    properties.iloc[:2].to_csv(raw_dir / "item_properties_part1.csv", index=False)
    properties.iloc[2:].to_csv(raw_dir / "item_properties_part2.csv", index=False)
    pd.DataFrame({"categoryid": [77, 78], "parentid": [0, 0]}).to_csv(
        raw_dir / "category_tree.csv", index=False
    )


def test_adapter_canonicalizes_events_and_audits_invalid_rows(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    make_raw(raw_dir)
    events, invalid = RetailrocketAdapter(raw_dir).load_events()

    assert events.columns.tolist() == ["event_id", "timestamp", "user_id", "item_id", "event_type"]
    assert len(events) == 12
    assert invalid["invalid_reason"].str.contains("missing_timestamp").sum() == 1
    assert invalid["invalid_reason"].str.contains("unsupported_event_type").sum() == 1
    assert events.loc[0, "event_id"] == 0


def test_k_core_repeats_until_both_event_degrees_hold() -> None:
    frame = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3],
            "item_id": [10, 11, 11, 12, 12],
            "event_id": range(5),
        }
    )
    filtered, rounds = iterative_k_core(frame, k=2)
    assert filtered.empty
    assert rounds >= 1


def test_chronological_split_is_stable_and_nonempty() -> None:
    frame = pd.DataFrame(
        {
            "event_id": range(10),
            "timestamp": [1, 2, 3, 4, 5, 6, 7, 8, 8, 9],
        }
    )
    partitions, metadata = chronological_partitions(frame, (0.8, 0.1, 0.1))
    assert [len(partitions[name]) for name in ("train", "validation", "test")] == [8, 1, 1]
    assert partitions["train"].iloc[-1]["event_id"] == 7
    assert partitions["validation"].iloc[0]["event_id"] == 8
    assert metadata["actual_ratios"]["train"] == pytest.approx(0.8)


def test_preprocess_writes_contract_artifacts_and_statistics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_dir = tmp_path / "raw"
    make_raw(raw_dir)
    output = preprocess_retailrocket(
        raw_dir,
        tmp_path / "processed",
        run_id="retailrocket_test_k3",
        k_core=3,
    )
    progress_output = capsys.readouterr().out
    assert "RUNNING step 1/11" in progress_output
    assert "K-core converged" in progress_output
    assert "100% [####################] DONE step 11/11" in progress_output

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["split_configs"]) == {"80-10-10", "70-10-20"}
    assert manifest["k_core"]["count_basis"] == "interaction_event_rows"
    assert (output / "split_80-10-10" / "train.csv").is_file()
    assert (output / "split_70-10-20" / "test.csv").is_file()
    assert (output / "inventory_history.csv").is_file()
    assert (output / "category_history.csv").is_file()
    assert "stage_status.csv" in manifest["artifacts"]
    assert manifest["split_configs"]["80-10-10"]["partitions"]["train"][
        "start_timestamp_utc"
    ].endswith("+00:00")
    for relative_path, expected_hash in manifest["artifacts"].items():
        assert sha256_file(output / relative_path) == expected_hash

    stats = pd.read_csv(output / "preprocessing_statistics.csv")
    assert stats.columns.tolist() == STAT_COLUMNS
    core = stats.loc[
        (stats["split_config"] == "80-10-10") & (stats["stage"] == "kcore_k3")
    ].iloc[0]
    assert core["interaction_total"] == 9
    assert core["density"] == pytest.approx(1.0)
    assert stats.loc[stats["stage"] == "split_train", "partition_ratio"].notna().all()
    assert pd.read_csv(output / "invalid_events.csv")["invalid_reason"].notna().all()

    assert (
        preprocess_retailrocket(
            raw_dir,
            tmp_path / "processed",
            run_id="retailrocket_test_k3",
            k_core=3,
        )
        == output
    )
    with pytest.raises(FileExistsError, match="does not match this run"):
        preprocess_retailrocket(
            raw_dir,
            tmp_path / "processed",
            run_id="retailrocket_test_k3",
            k_core=4,
        )


def test_preprocess_handles_inputs_without_invalid_events(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    make_raw(raw_dir)
    events_path = raw_dir / "events.csv"
    events = pd.read_csv(events_path)
    events = events.loc[
        events["timestamp"].notna()
        & events["event"].isin({"view", "addtocart", "transaction"})
    ]
    events.to_csv(events_path, index=False)

    output = preprocess_retailrocket(
        raw_dir,
        tmp_path / "processed",
        run_id="retailrocket_valid_only_k3",
        k_core=3,
    )

    invalid = pd.read_csv(output / "invalid_events.csv")
    assert invalid.empty
    assert (output / "split_80-10-10" / "train.csv").is_file()


def test_inventory_and_category_history_preserve_order_and_unknown_values(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    make_raw(raw_dir)
    adapter = RetailrocketAdapter(raw_dir)
    properties, _ = adapter.load_properties()
    inventory = adapter.extract_inventory(properties)
    categories = adapter.extract_categories(properties)

    assert inventory["available"].tolist() == [1, 0]
    assert inventory["availability_status"].tolist() == ["available", "unavailable"]
    assert categories["category_id"].tolist() == [77, 78]


def test_progress_reporter_shows_nested_and_overall_completion() -> None:
    output = StringIO()
    progress = ProgressReporter(total_steps=2, stream=output)
    with progress.task("load data"):
        progress.update(1, 2, "read first half")
    with progress.task("save results"):
        pass

    text = output.getvalue()
    assert "RUNNING step 1/2: load data" in text
    assert "RUNNING step 1/2: read first half (1/2)" in text
    assert "DONE step 2/2: save results" in text
    assert progress.completed_steps == 2


def test_publish_retries_permission_error_and_replaces_existing_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_path = tmp_path / ".run.tmp"
    final_dir = tmp_path / "run"
    temp_path.mkdir()
    (temp_path / "new.txt").write_text("new", encoding="utf-8")
    original_replace = preprocessing_module.os.replace
    replace_calls = 0
    sleep_calls: list[float] = []

    def replace_with_temporary_lock(source: Path, target: Path) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls < 3:
            raise PermissionError("temporary Windows file lock")
        original_replace(source, target)

    monkeypatch.setattr(preprocessing_module.os, "replace", replace_with_temporary_lock)
    monkeypatch.setattr(preprocessing_module.time, "sleep", sleep_calls.append)

    preprocessing_module._publish_run_directory(temp_path, final_dir)

    assert replace_calls == 3
    assert sleep_calls == [0.5, 0.5]
    assert (final_dir / "new.txt").read_text(encoding="utf-8") == "new"
    assert not temp_path.exists()


def test_publish_preserves_existing_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_path = tmp_path / ".run.tmp"
    final_dir = tmp_path / "run"
    temp_path.mkdir()
    final_dir.mkdir()
    (temp_path / "new.txt").write_text("new", encoding="utf-8")
    (final_dir / "old.txt").write_text("old", encoding="utf-8")
    replace_calls = 0

    def unexpected_replace(source: Path, target: Path) -> None:
        nonlocal replace_calls
        replace_calls += 1

    monkeypatch.setattr(preprocessing_module.os, "replace", unexpected_replace)

    with pytest.raises(FileExistsError, match="choose a new run_id"):
        preprocessing_module._publish_run_directory(temp_path, final_dir)

    assert replace_calls == 0
    assert (final_dir / "old.txt").read_text(encoding="utf-8") == "old"
    assert (temp_path / "new.txt").read_text(encoding="utf-8") == "new"


def test_publish_falls_back_to_copy_after_fifteen_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_path = tmp_path / ".run.tmp"
    final_dir = tmp_path / "run"
    temp_path.mkdir()
    (temp_path / "artifact.csv").write_text("data", encoding="utf-8")
    replace_calls = 0
    sleep_calls: list[float] = []
    clock = [100.0]
    copy_calls = 0
    original_copytree = preprocessing_module.shutil.copytree

    def always_locked(source: Path, target: Path) -> None:
        nonlocal replace_calls
        replace_calls += 1
        raise PermissionError("temporary Windows file lock")

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        clock[0] += seconds

    def count_copytree(source: Path, target: Path, **kwargs: object) -> Path:
        nonlocal copy_calls
        copy_calls += 1
        return original_copytree(source, target, **kwargs)

    monkeypatch.setattr(preprocessing_module.os, "replace", always_locked)
    monkeypatch.setattr(preprocessing_module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(preprocessing_module.time, "sleep", fake_sleep)
    monkeypatch.setattr(preprocessing_module.shutil, "copytree", count_copytree)

    preprocessing_module._publish_run_directory(temp_path, final_dir)

    assert replace_calls == 31
    assert len(sleep_calls) == 30
    assert all(seconds == 0.5 for seconds in sleep_calls)
    assert copy_calls == 1
    assert (final_dir / "artifact.csv").read_text(encoding="utf-8") == "data"
    assert not temp_path.exists()


def test_publish_cleans_partial_copy_and_preserves_copy_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_path = tmp_path / ".run.tmp"
    final_dir = tmp_path / "run"
    temp_path.mkdir()
    replace_calls = 0
    clock = [0.0]

    def always_locked(source: Path, target: Path) -> None:
        nonlocal replace_calls
        replace_calls += 1
        raise PermissionError("temporary Windows file lock")

    def fake_sleep(seconds: float) -> None:
        clock[0] += seconds

    def fail_copytree(source: Path, target: Path, **kwargs: object) -> None:
        (target / "partial.txt").write_text("partial", encoding="utf-8")
        raise PermissionError("copy failed")

    monkeypatch.setattr(preprocessing_module.os, "replace", always_locked)
    monkeypatch.setattr(preprocessing_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(preprocessing_module.time, "sleep", fake_sleep)
    monkeypatch.setattr(preprocessing_module.shutil, "copytree", fail_copytree)

    with pytest.raises(PermissionError, match="copy failed"):
        preprocessing_module._publish_run_directory(temp_path, final_dir)

    assert replace_calls == 31
    assert not final_dir.exists()
    assert temp_path.exists()
