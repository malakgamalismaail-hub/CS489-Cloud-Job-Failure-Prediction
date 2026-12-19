"""Render reproducible figures from the completed EC2 evaluation."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

COLORS = ["#285e93", "#b94e24"]
LABELS = ["Logistic Regression", "XGBoost"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("figure_directory", type=Path)
    args = parser.parse_args()
    results = json.loads((args.run_directory / "metrics.json").read_text())
    models = results["models"]
    if [model["model"] for model in models] != LABELS:
        raise ValueError("Expected the frozen Logistic Regression and XGBoost pair")
    scores = pd.read_csv(args.run_directory / "test_predictions.csv")
    y = scores["failed_within_60m"]
    expected = results["counts"]["test"]
    if len(y) != expected["rows"] or int(y.sum()) != expected["failures"]:
        raise ValueError("Predictions do not match the recorded test counts")
    args.figure_directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(args.figure_directory / (name + ".png"), dpi=240, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    common_max = max(model["tn"] for model in models)
    for ax, name, model in zip(axes, LABELS, models):
        matrix = [[model["tn"], model["fp"]], [model["fn"], model["tp"]]]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=common_max)
        for i, row in enumerate(matrix):
            for j, count in enumerate(row):
                ax.text(j, i, str(count), ha="center", va="center",
                        color="white" if count > common_max / 2 else "#14283d", fontsize=16)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Failure"],
               yticklabels=["Normal", "Failure"], xlabel="Predicted", ylabel="Actual",
               title=f"{name} ({model['threshold']:.2f})")
    fig.suptitle(f"Test confusion matrices · {len(y)} tasks")
    save(fig, "confusion_matrices")

    for chart in ("roc", "precision_recall"):
        fig, ax = plt.subplots(figsize=(6.6, 4.5), layout="constrained")
        for prefix, name, model, color in zip(("baseline", "proposed"), LABELS, models, COLORS):
            probabilities = scores[prefix + "_score"]
            if chart == "roc":
                x, y_axis, _ = roc_curve(y, probabilities)
                legend = f"{name} · AUC {model['roc_auc']:.3f}"
                ax.plot(x, y_axis, label=legend, color=color, lw=2)
            else:
                y_axis, x, _ = precision_recall_curve(y, probabilities)
                legend = f"{name} · AP {model['average_precision']:.3f}"
                ax.step(x, y_axis, where="post", label=legend, color=color, lw=2)
        if chart == "roc":
            ax.plot([0, 1], [0, 1], "--", color="0.55", label="Chance")
            ax.set(xlabel="False-positive rate", ylabel="Failure recall", title="ROC curve")
        else:
            ax.axhline(y.mean(), ls="--", color="0.55", label=f"Failure prevalence · {y.mean():.2%}")
            ax.set(xlabel="Failure recall", ylabel="Failure precision", title="Precision–recall curve")
        ax.set(xlim=(0, 1), ylim=(0, 1.03))
        ax.grid(alpha=.18)
        ax.legend(loc="best", frameon=False)
        save(fig, chart)

    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    fields = ["accuracy", "precision", "recall", "f1"]
    for offset, name, model, color in zip((-.18, .18), LABELS, models, COLORS):
        ax.bar([i + offset for i in range(4)], [model[f] for f in fields], .34, color=color, label=name)
    ax.set(xticks=range(4), xticklabels=["Accuracy", "Failure precision", "Failure recall", "Failure F1"],
           ylabel="Score", ylim=(0, 1.12), title="Test performance at frozen thresholds")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=.18)
    save(fig, "threshold_performance")

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, title, field in zip(
        axes, ("Training (ms)", "Inference per 717-row batch (ms)"),
        ("training_seconds", "inference_batch_median_ms")
    ):
        vals = [model[field] * (1000 if field == "training_seconds" else 1) for model in models]
        bars = ax.bar(["Logistic", "XGBoost"], vals, color=COLORS, width=.55)
        ax.set(title=title, ylim=(0, max(vals) * 1.22))
        ax.bar_label(bars, fmt="%.2f")
    save(fig, "training_inference_time")

    fig, ax = plt.subplots(figsize=(7.5, 3.1), layout="constrained")
    for idx, (key, color) in enumerate(zip(("baseline", "proposed"), COLORS)):
        lead = scores[key + "_lead_seconds"].dropna().sort_values() / 60
        ax.scatter(lead, [idx] * len(lead), c=color, alpha=.78)
    ax.set(yticks=[0, 1], yticklabels=[f"{name} (n={m['tp']})" for name, m in zip(LABELS, models)],
           xlabel="Minutes from scheduling to failure", title="Warning lead time for detected failures",
           ylim=(-.5, 1.5))
    ax.grid(axis="x", alpha=.22)
    save(fig, "warning_lead_time")


if __name__ == "__main__":
    main()
