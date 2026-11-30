"""Export MS3 summary tables and figures without training or loading raw data."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ms3"
FULL = OUT / "full_v1"
EXPORTS = OUT / "exports"
FIGURES = OUT / "figures"
COLORS = ["#0072B2", "#D55E00", "#009E73"]
MODELS = ["mf", "twotower", "lightgcn", "sasrec"]
LABELS = {"mf": "MF", "twotower": "TwoTower", "lightgcn": "LightGCN", "sasrec": "SASRec"}


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (EXPORTS / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval_columns(row):
    flat = {}
    for key, value in row.items():
        if isinstance(value, dict):
            flat[key + "_mean"] = value["mean"]
            ci = value["ci95"]
            flat[key + "_ci95_low"] = ci[0] if ci else None
            flat[key + "_ci95_high"] = ci[1] if ci else None
        elif key == "ci95":
            flat["ci95_low"] = value[0] if value else None
            flat["ci95_high"] = value[1] if value else None
        else:
            flat[key] = value
    return flat


def points(ax, rows, conditions, metric, label, color, offset):
    ordered = [next(r for r in rows if r["condition"] == c) for c in conditions]
    values = [r[metric]["mean"] for r in ordered]
    errors = np.array([[v - r[metric]["ci95"][0], r[metric]["ci95"][1] - v]
                       for v, r in zip(values, ordered)]).T
    ax.errorbar(np.arange(len(conditions)) + offset, values, yerr=errors,
                fmt="o", color=color, capsize=3, markersize=4, label=label,
                linewidth=1)
    ax.axhline(0, color="0.5", linewidth=0.7)
    if np.max(np.abs(np.asarray(values))) < 1e-12 and np.max(errors) < 1e-12:
        ax.set_ylim(-0.01, 0.01)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name, title, handles, labels):
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.045), frameon=False)
    fig.text(0.5, 0.012,
             "Intervention minus paired honest baseline; 95% Student-t CIs over five training seeds per target.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / (name + "." + suffix), dpi=180)
    plt.close(fig)


def main():
    report = json.loads((FULL / "summary.json").read_text())
    assert report["complete"] and report["completed"] == report["expected"] == 615
    assert len(report["individual_rows"]) == 540
    assert len(report["summary"]) == 108
    assert all(r["n_seeds"] == 5 for r in report["summary"])
    assert all(r["n_seeds"] in (0, 5) for r in report["paired_contrasts"])
    EXPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    write_csv("interventions.csv", report["individual_rows"])
    write_csv("summary.csv", [interval_columns(r) for r in report["summary"]])
    write_csv("paired_contrasts.csv", [interval_columns(r) for r in report["paired_contrasts"]])
    noise = []
    for row in report["honest_training_variation"]:
        for pair in row["pairs"]:
            noise.append({k: row[k] for k in ("dataset", "model", "target_seed")} | pair)
    write_csv("honest_training_variation.csv", noise)
    quality_paths = sorted((OUT / "quality_v1").glob("*.json"))
    quality = ([json.loads(p.read_text()) for p in quality_paths] if quality_paths
               else json.loads((OUT / "quality_summary.json").read_text()))
    assert len(quality) == 20
    quality = [{k: row[k] for k in ("model", "train_seed", "metrics", "popularity",
                                    "protocol", "source_hash")} for row in quality]
    (OUT / "quality_summary.json").write_text(json.dumps(quality, indent=2, allow_nan=False) + "\n")
    assert {(r["model"], r["train_seed"]) for r in quality} == {
        (model, seed) for model in MODELS for seed in range(5)}
    quality_rows = []
    for row in quality:
        quality_rows.append({"model": row["model"], "train_seed": row["train_seed"],
                             "protocol": row["protocol"], "source_hash": row["source_hash"],
                             **row["metrics"],
                             **{"popularity_" + k: v for k, v in row["popularity"].items()}})
    write_csv("quality.csv", quality_rows)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})

    conditions = ["position_start", "position_random", "position_end"]
    for dataset in ("kuairec", "syn_niche"):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), squeeze=False)
        for target in range(3):
            for i, alpha in enumerate((0.01, 0.05)):
                rows = [r for r in report["summary"] if r["dataset"] == dataset
                        and r["model"] == "sasrec" and r["target_seed"] == target and r["alpha"] == alpha]
                for j, metric in enumerate(("target_exposure_gain", "target_welfare_gain")):
                    ax = axes[j, target]
                    points(ax, rows, conditions, metric, f"Participation {alpha:.0%}", COLORS[i], (i - 0.5) * 0.16)
                    ax.set_xticks(range(3), ["Start", "Random", "End"])
            axes[0, target].set_title(("Target " if dataset == "kuairec" else "World ") + str(target))
        axes[0, 0].set_ylabel("Target-group top-10 exposure change")
        axes[1, 0].set_ylabel("Target-group welfare change")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        scale = "normalized DCG@10" if dataset == "kuairec" else "top-1 utility"
        save(fig, "position_" + dataset,
             f"SASRec position experiment: {dataset} (three events/member; welfare: {scale})", handles, labels)

    conditions = ["multi_single", "multi_related3", "multi_matched3"]
    for alpha in (0.01, 0.05):
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), squeeze=False)
        for col, model in enumerate(MODELS):
            for target in range(3):
                rows = [r for r in report["summary"] if r["dataset"] == "kuairec"
                        and r["model"] == model and r["target_seed"] == target and r["alpha"] == alpha]
                for j, metric in enumerate(("target_exposure_gain", "related3_group_welfare_gain")):
                    ax = axes[j, col]
                    points(ax, rows, conditions, metric, f"Target {target}", COLORS[target], (target - 1) * 0.16)
                    ax.set_xticks(range(3), ["Single", "Related", "Matched"])
            axes[0, col].set_title(LABELS[model])
        axes[0, 0].set_ylabel("Primary-target exposure change")
        axes[1, 0].set_ylabel("Related-group welfare change")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        save(fig, f"multi_item_alpha{int(alpha * 100):02}",
             f"KuaiRec multi-item experiment: participation {alpha:.0%}, six total events/member",
             handles, labels)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, metric in zip(axes, ("recall@20", "ndcg@20")):
        for i, model in enumerate(MODELS):
            vals = [r["metrics"][metric] for r in quality if r["model"] == model]
            ax.scatter(i + np.linspace(-0.1, 0.1, 5), vals, color=COLORS[0], s=22)
            ax.plot([i - 0.2, i + 0.2], [np.mean(vals)] * 2, color="black", linewidth=2)
        pop = [r["popularity"][metric] for r in quality]
        assert np.allclose(pop, pop[0])
        ax.axhline(pop[0], color=COLORS[1], linestyle="--", label="Popularity")
        ax.set_xticks(range(4), [LABELS[m] for m in MODELS])
        ax.set_ylabel(metric.upper())
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("KuaiRec temporal leave-last-out quality")
    fig.text(0.5, 0.02, "Dots: five training seeds. Black bars: means. Full-item ranking; seen items excluded.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / ("quality." + suffix), dpi=180)
    plt.close(fig)
    print(json.dumps({"fits": 615, "interventions": 540, "summary_cells": 108,
                      "paired_contrasts": len(report["paired_contrasts"]), "quality_checks": 20,
                      "pareto_successes": sum(r["pareto"] for r in report["individual_rows"]),
                      "csv_files": len(list(EXPORTS.glob("*.csv"))), "figures": 5}))


if __name__ == "__main__":
    main()
