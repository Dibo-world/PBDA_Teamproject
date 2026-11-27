"""Generate publication PNG and PDF figures strictly from verified report CSVs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .model_comparison import _read_json
    from .preprocessing import (
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from .progress import ProgressReporter
else:
    from model_comparison import _read_json
    from preprocessing import (
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from progress import ProgressReporter


PLOTTING_STAGE_VERSION = 2
PROTOCOLS = ("all_catalog", "shared_candidate")
PRIMARY_METRICS = ("ndcg", "recall")
SCOPES = ("all_users", "warm_users")
MODEL_ORDER = ("ALS", "BPR", "LightGCN", "ALS+BPR", "Hybrid")
MODEL_COLORS = {
    "ALS": "#1f77b4",
    "BPR": "#ff7f0e",
    "LightGCN": "#2ca02c",
    "ALS+BPR": "#9467bd",
    "Hybrid": "#d62728",
}
REQUIRED_SOURCE_CSVS = (
    "paper_k_heatmap_table.csv",
    "ablation_metrics.csv",
    "category_ablation_metrics.csv",
    "seed_summary.csv",
    "paired_inventory_metrics.csv",
    "inventory_validation_sensitivity_metrics.csv",
)


def _save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def _seed_note(seed_count: int) -> str:
    if seed_count >= 3:
        return f"seeds={seed_count} (mean ± 95% CI)"
    if seed_count == 2:
        return f"seeds={seed_count} (mean ± sample std; CI requires >=3 seeds)"
    return f"seeds={seed_count} (single seed; std/CI unavailable)"


def _plot_k_curves(
    k_df: pd.DataFrame,
    out_dir: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for protocol in PROTOCOLS:
        for metric in PRIMARY_METRICS:
            for scope in SCOPES:
                subset = k_df.loc[
                    (k_df["comparison_protocol"] == protocol)
                    & (k_df["metric"] == metric)
                    & (k_df["scope"] == scope)
                ]
                splits = sorted(subset["split_config"].unique())
                fig, axes = plt.subplots(
                    1, len(splits), figsize=(6 * len(splits), 4.5), sharey=True
                )
                if len(splits) == 1:
                    axes = [axes]
                seed_count = (
                    int(subset["seed_count"].max()) if not subset.empty else 0
                )
                for ax, split_cfg in zip(axes, splits):
                    sp = subset.loc[subset["split_config"] == split_cfg]
                    for model_name in MODEL_ORDER:
                        mdf = sp.loc[sp["model"] == model_name].sort_values("k")
                        if mdf.empty:
                            continue
                        ax.plot(
                            mdf["k"],
                            mdf["mean"],
                            marker="o",
                            markersize=3,
                            linewidth=1.8,
                            color=MODEL_COLORS[model_name],
                            label=model_name,
                        )
                    ax.set_title(f"Split {split_cfg}")
                    ax.set_xlabel("K")
                    ax.grid(True, alpha=0.3)
                axes[0].set_ylabel(metric.upper())
                axes[-1].legend(loc="best", fontsize=8)
                fig.suptitle(
                    f"Retailrocket | {protocol} | {metric.upper()}@K | {scope} | "
                    f"inventory=off | n_seeds={seed_count}",
                    fontsize=10,
                )
                fig.tight_layout()
                stem = out_dir / f"k_curve_{protocol}_{metric}_{scope}"
                saved = _save_figure(fig, stem)
                records.append(
                    {
                        "kind": "k_curve",
                        "protocol": protocol,
                        "metric": metric,
                        "scope": scope,
                        "run_id": run_id,
                        "source_csv": "paper_k_heatmap_table.csv",
                        "files": [p.name for p in saved],
                    }
                )
    return records


def _plot_ablation_bars(
    ablation_df: pd.DataFrame,
    out_dir: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    ablation_order = (
        "category_off",
        "category_on",
        "lightgcn_only",
        "als_bpr_selected",
        "hybrid_equal_weight",
        "hybrid_selected",
        "candidate_source_als_only",
        "candidate_source_bpr_only",
        "candidate_source_union",
    )
    ablation_50 = ablation_df.loc[
        (ablation_df["k"] == 50)
        & (ablation_df["comparison_protocol"] == "shared_candidate")
    ].copy()
    for metric in PRIMARY_METRICS:
        for scope in SCOPES:
            subset = ablation_50.loc[ablation_50["scope"] == scope]
            splits = sorted(subset["split_config"].unique())
            fig, axes = plt.subplots(
                1, len(splits), figsize=(7 * len(splits), 4.8), sharey=True
            )
            if len(splits) == 1:
                axes = [axes]
            seed_count = int(subset["seed"].nunique()) if not subset.empty else 0
            for ax, split_cfg in zip(axes, splits):
                sp = subset.loc[subset["split_config"] == split_cfg]
                labels: list[str] = []
                means: list[float] = []
                stds: list[float] = []
                for abl in ablation_order:
                    rows = sp.loc[sp["ablation"] == abl]
                    if rows.empty:
                        continue
                    # For category_off/category_on there may be multiple losses; group by loss if so
                    if abl in {"category_off", "category_on"}:
                        for loss_name in sorted(rows["loss"].dropna().unique()):
                            sub = rows.loc[rows["loss"] == loss_name]
                            vals = sub[metric].to_numpy(dtype=np.float64)
                            labels.append(f"{abl}\n({loss_name.removeprefix('loss_')})")
                            means.append(float(vals.mean()))
                            stds.append(
                                float(vals.std(ddof=1)) if len(vals) >= 2 else 0.0
                            )
                    else:
                        vals = rows[metric].to_numpy(dtype=np.float64)
                        labels.append(abl)
                        means.append(float(vals.mean()))
                        stds.append(
                            float(vals.std(ddof=1)) if len(vals) >= 2 else 0.0
                        )
                x = np.arange(len(labels))
                yerr = stds if seed_count >= 2 else None
                ax.bar(x, means, yerr=yerr, capsize=3, color="#4c72b0", alpha=0.88)
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
                ax.set_title(f"Split {split_cfg}")
                ax.grid(True, axis="y", alpha=0.3)
            axes[0].set_ylabel(f"{metric.upper()}@50")
            fig.suptitle(
                f"Retailrocket | shared_candidate Ablations | {metric.upper()}@50 | "
                f"{scope} | n_seeds={seed_count}",
                fontsize=10,
            )
            fig.tight_layout()
            stem = out_dir / f"ablation_{metric}_{scope}"
            saved = _save_figure(fig, stem)
            records.append(
                {
                    "kind": "ablation",
                    "protocol": "shared_candidate",
                    "metric": metric,
                    "scope": scope,
                    "run_id": run_id,
                    "source_csv": "ablation_metrics.csv",
                    "files": [p.name for p in saved],
                }
            )
    return records


def _plot_seed_confidence(
    seed_summary_df: pd.DataFrame,
    out_dir: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    sub_50 = seed_summary_df.loc[seed_summary_df["k"] == 50]
    seed_cols = sorted(
        [
            c
            for c in sub_50.columns
            if c.startswith("seed_") and c.removeprefix("seed_").isdigit()
        ],
        key=lambda c: int(c.removeprefix("seed_")),
    )
    for protocol in PROTOCOLS:
        for metric in PRIMARY_METRICS:
            for scope in SCOPES:
                subset = sub_50.loc[
                    (sub_50["comparison_protocol"] == protocol)
                    & (sub_50["metric"] == metric)
                    & (sub_50["scope"] == scope)
                ]
                splits = sorted(subset["split_config"].unique())
                fig, axes = plt.subplots(
                    1, len(splits), figsize=(6 * len(splits), 4.5), sharey=True
                )
                if len(splits) == 1:
                    axes = [axes]
                seed_count = (
                    int(subset["seed_count"].max()) if not subset.empty else 0
                )
                for ax, split_cfg in zip(axes, splits):
                    sp = subset.loc[subset["split_config"] == split_cfg]
                    x_positions = np.arange(len(MODEL_ORDER))
                    for idx, model_name in enumerate(MODEL_ORDER):
                        row = sp.loc[sp["model"] == model_name]
                        if row.empty:
                            continue
                        rec = row.iloc[0]
                        color = MODEL_COLORS[model_name]
                        err = (
                            float(rec["ci_half_width_95"])
                            if int(rec["seed_count"]) >= 3
                            and pd.notna(rec["ci_half_width_95"])
                            else (
                                float(rec["std"])
                                if int(rec["seed_count"]) >= 2 and pd.notna(rec["std"])
                                else None
                            )
                        )
                        ax.errorbar(
                            idx,
                            float(rec["mean"]),
                            yerr=err,
                            fmt="o",
                            color=color,
                            ecolor=color,
                            capsize=5,
                            markersize=7,
                        )
                        for col in seed_cols:
                            val = rec[col]
                            if pd.notna(val):
                                ax.scatter(
                                    idx,
                                    float(val),
                                    color=color,
                                    alpha=0.45,
                                    s=24,
                                    zorder=3,
                                )
                    ax.set_xticks(x_positions)
                    ax.set_xticklabels(MODEL_ORDER, rotation=20, fontsize=8)
                    ax.set_title(f"Split {split_cfg}")
                    ax.grid(True, axis="y", alpha=0.3)
                axes[0].set_ylabel(f"{metric.upper()}@50")
                fig.suptitle(
                    f"Retailrocket | {protocol} | {metric.upper()}@50 | {scope} | "
                    f"{_seed_note(seed_count)}",
                    fontsize=9.5,
                )
                fig.tight_layout()
                stem = out_dir / f"seed_confidence_{protocol}_{metric}_{scope}"
                saved = _save_figure(fig, stem)
                records.append(
                    {
                        "kind": "seed_confidence",
                        "protocol": protocol,
                        "metric": metric,
                        "scope": scope,
                        "run_id": run_id,
                        "source_csv": "seed_summary.csv",
                        "files": [p.name for p in saved],
                    }
                )
    return records


def _plot_inventory_paired_difference(
    paired_inv_df: pd.DataFrame,
    out_dir: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for metric in PRIMARY_METRICS:
        for scope in SCOPES:
            subset = paired_inv_df.loc[
                (paired_inv_df["metric"] == metric) & (paired_inv_df["scope"] == scope)
            ]
            splits = sorted(subset["split_config"].unique())
            fig, axes = plt.subplots(
                1, len(splits), figsize=(6 * len(splits), 4.5), sharey=True
            )
            if len(splits) == 1:
                axes = [axes]
            seed_count = int(subset["seed_count"].max()) if not subset.empty else 0
            gamma_val = (
                float(subset["gamma"].iloc[0]) if not subset.empty else 1.5
            )
            for ax, split_cfg in zip(axes, splits):
                sp = subset.loc[subset["split_config"] == split_cfg].sort_values("k")
                if not sp.empty:
                    ax.plot(
                        sp["k"],
                        sp["delta_mean"],
                        marker="o",
                        markersize=3.5,
                        color="#d62728",
                        linewidth=1.8,
                        label="on - off delta",
                    )
                    if seed_count >= 2 and sp["delta_std"].notna().any():
                        std_vals = sp["delta_std"].fillna(0.0).to_numpy(dtype=np.float64)
                        mean_vals = sp["delta_mean"].to_numpy(dtype=np.float64)
                        ax.fill_between(
                            sp["k"],
                            mean_vals - std_vals,
                            mean_vals + std_vals,
                            color="#d62728",
                            alpha=0.18,
                        )
                ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
                ax.set_title(f"Split {split_cfg}")
                ax.set_xlabel("K")
                ax.grid(True, alpha=0.3)
            axes[0].set_ylabel(f"Paired Delta {metric.upper()}")
            fig.suptitle(
                f"Retailrocket | Event-Time Query Inventory Paired Delta (gamma={gamma_val}) | "
                f"{metric.upper()} | {scope} | n_seeds={seed_count}",
                fontsize=9.5,
            )
            fig.tight_layout()
            stem = out_dir / f"inventory_paired_difference_{metric}_{scope}"
            saved = _save_figure(fig, stem)
            records.append(
                {
                    "kind": "inventory_paired_difference",
                    "protocol": "event_query_level",
                    "metric": metric,
                    "scope": scope,
                    "run_id": run_id,
                    "source_csv": "paired_inventory_metrics.csv",
                    "files": [p.name for p in saved],
                }
            )
    return records


def _plot_inventory_k_curves(
    paired_inv_df: pd.DataFrame,
    out_dir: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for metric in PRIMARY_METRICS:
        for scope in SCOPES:
            subset = paired_inv_df.loc[
                (paired_inv_df["metric"] == metric) & (paired_inv_df["scope"] == scope)
            ]
            splits = sorted(subset["split_config"].unique())
            fig, axes = plt.subplots(
                1, len(splits), figsize=(6 * len(splits), 4.5), sharey=True
            )
            if len(splits) == 1:
                axes = [axes]
            seed_count = int(subset["seed_count"].max()) if not subset.empty else 0
            gamma_val = (
                float(subset["gamma"].iloc[0]) if not subset.empty else 1.5
            )
            for ax, split_cfg in zip(axes, splits):
                sp = subset.loc[subset["split_config"] == split_cfg].sort_values("k")
                if not sp.empty:
                    ax.plot(
                        sp["k"],
                        sp["off_mean"],
                        marker="o",
                        markersize=3,
                        linestyle="--",
                        linewidth=1.8,
                        color="#4c72b0",
                        label="Inventory Off",
                    )
                    ax.plot(
                        sp["k"],
                        sp["on_mean"],
                        marker="o",
                        markersize=3,
                        linestyle="-",
                        linewidth=1.8,
                        color="#d62728",
                        label=f"Inventory On (gamma={gamma_val:g})",
                    )
                ax.set_title(f"Split {split_cfg}")
                ax.set_xlabel("K")
                ax.grid(True, alpha=0.3)
            axes[0].set_ylabel(f"{metric.upper()}@K")
            axes[-1].legend(loc="best", fontsize=8)
            fig.suptitle(
                f"Retailrocket | Event-Time Query Inventory Off vs On (gamma={gamma_val:g}) | "
                f"{metric.upper()}@K | {scope} | n_seeds={seed_count}",
                fontsize=9.5,
            )
            fig.tight_layout()
            stem = out_dir / f"inventory_k_curve_{metric}_{scope}"
            saved = _save_figure(fig, stem)
            records.append(
                {
                    "kind": "inventory_k_curve",
                    "protocol": "event_query_level",
                    "metric": metric,
                    "scope": scope,
                    "run_id": run_id,
                    "source_csv": "paired_inventory_metrics.csv",
                    "files": [p.name for p in saved],
                }
            )
    return records


def _plot_validation_inventory_gamma(
    val_sens_df: pd.DataFrame,
    out_dir: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    sub_50 = val_sens_df.loc[val_sens_df["k"] == 50].copy()
    sub_50["condition"] = np.where(
        sub_50["inventory_enabled"],
        sub_50["gamma"].map(lambda g: f"on (g={g:g})"),
        "off",
    )
    condition_order = ["off", "on (g=0.5)", "on (g=1)", "on (g=1.5)", "on (g=2)"]
    for metric in PRIMARY_METRICS:
        for scope in SCOPES:
            subset = sub_50.loc[sub_50["scope"] == scope]
            splits = sorted(subset["split_config"].unique())
            fig, axes = plt.subplots(
                1, len(splits), figsize=(6 * len(splits), 4.5), sharey=True
            )
            if len(splits) == 1:
                axes = [axes]
            seed_count = int(subset["seed"].nunique()) if not subset.empty else 0
            for ax, split_cfg in zip(axes, splits):
                sp = subset.loc[subset["split_config"] == split_cfg]
                labels = [c for c in condition_order if (sp["condition"] == c).any()]
                means = [
                    float(sp.loc[sp["condition"] == c, metric].mean())
                    for c in labels
                ]
                x = np.arange(len(labels))
                ax.bar(x, means, color="#55a868", alpha=0.88)
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=20, fontsize=8)
                ax.set_title(f"Split {split_cfg}")
                ax.grid(True, axis="y", alpha=0.3)
            axes[0].set_ylabel(f"Validation {metric.upper()}@50")
            fig.suptitle(
                f"Retailrocket | Validation Inventory Gamma Sensitivity | "
                f"{metric.upper()}@50 | {scope} | n_seeds={seed_count}",
                fontsize=9.5,
            )
            fig.tight_layout()
            stem = out_dir / f"validation_inventory_gamma_{metric}_{scope}"
            saved = _save_figure(fig, stem)
            records.append(
                {
                    "kind": "validation_inventory_gamma",
                    "protocol": "event_query_level_validation",
                    "metric": metric,
                    "scope": scope,
                    "run_id": run_id,
                    "source_csv": "inventory_validation_sensitivity_metrics.csv",
                    "files": [p.name for p in saved],
                }
            )
    return records


def generate_run_figures(processed_root: Path, run_id: str) -> Path:
    """Render all required PNG/PDF figures strictly from verified report CSVs."""
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    run_dir = Path(processed_root) / run_id
    reports_dir = run_dir / "reports"
    report_config_path = reports_dir / "report_config.json"
    if not report_config_path.is_file():
        raise FileNotFoundError(
            f"report_config.json not found; run report first: {report_config_path}"
        )
    report_config = _read_json(report_config_path)
    report_artifacts = report_config.get("artifacts", {})
    source_hashes: dict[str, str] = {}
    for csv_name in REQUIRED_SOURCE_CSVS:
        csv_path = reports_dir / csv_name
        if not csv_path.is_file():
            raise FileNotFoundError(f"Required report CSV not found: {csv_path}")
        actual_hash = sha256_file(csv_path)
        expected_hash = report_artifacts.get(csv_name)
        if not expected_hash or actual_hash != expected_hash:
            raise ValueError(
                f"Report CSV hash mismatch for {csv_name}: {csv_path}"
            )
        source_hashes[csv_name] = actual_hash

    figures_dir = run_dir / "figures"
    static_expected_fields = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "phase": "figures",
        "stage_version": PLOTTING_STAGE_VERSION,
        "generated_from_csv_only": True,
        "source_csv_sha256": source_hashes,
    }
    if figures_dir.exists():
        if not _verify_reusable_artifact_directory(
            figures_dir,
            config_filename="figure_manifest.json",
            stage="Plotting",
            expected_fields=static_expected_fields,
        ):
            raise RuntimeError("Figures directory unexpectedly disappeared")
        print(f"Reusing verified Plotting figures: {figures_dir}")
        return figures_dir

    progress = ProgressReporter(total_steps=6)
    with progress.task("Load verified report CSVs for plotting"):
        k_df = pd.read_csv(reports_dir / "paper_k_heatmap_table.csv")
        ablation_df = pd.read_csv(reports_dir / "ablation_metrics.csv")
        seed_summary_df = pd.read_csv(reports_dir / "seed_summary.csv")
        paired_inv_df = pd.read_csv(reports_dir / "paired_inventory_metrics.csv")
        val_sens_df = pd.read_csv(
            reports_dir / "inventory_validation_sensitivity_metrics.csv"
        )

    figures_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{figures_dir.name}.", dir=str(figures_dir.parent))
    )
    try:
        figure_records: list[dict[str, Any]] = []
        with progress.task("Render K-curve figures (PNG + PDF)"):
            figure_records.extend(_plot_k_curves(k_df, temp_dir, run_id))
        with progress.task("Render ablation bar figures (PNG + PDF)"):
            figure_records.extend(_plot_ablation_bars(ablation_df, temp_dir, run_id))
        with progress.task("Render seed confidence figures (PNG + PDF)"):
            figure_records.extend(_plot_seed_confidence(seed_summary_df, temp_dir, run_id))
        with progress.task("Render inventory paired and validation gamma figures"):
            figure_records.extend(
                _plot_inventory_k_curves(paired_inv_df, temp_dir, run_id)
            )
            figure_records.extend(
                _plot_inventory_paired_difference(paired_inv_df, temp_dir, run_id)
            )
            figure_records.extend(
                _plot_validation_inventory_gamma(val_sens_df, temp_dir, run_id)
            )
        with progress.task("Hash figures and publish figure_manifest.json"):
            artifacts = {
                path.name: sha256_file(path)
                for path in sorted(temp_dir.iterdir())
                if path.is_file() and path.name != "figure_manifest.json"
            }
            manifest = {
                **static_expected_fields,
                "figures": figure_records,
                "artifacts": artifacts,
                "code_sha256": sha256_code(Path(__file__).resolve().parent),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            (temp_dir / "figure_manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            _publish_run_directory(temp_dir, figures_dir, progress)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    return figures_dir
