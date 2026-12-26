
from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from dataset import create_dataloaders

from models import (
    build_model,
    count_parameters
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

RESULTS_DIR = PROJECT_ROOT / "results"


def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize()


def evaluate_model(model_name, device):

    checkpoint_path = (
        CHECKPOINT_DIR / f"{model_name}_best.pt"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    num_classes = checkpoint["num_classes"]

    class_mapping = checkpoint["class_mapping"]

    class_names = [
        name.split("/")[-1]
        for name, index in sorted(
            class_mapping.items(),
            key=lambda item: item[1]
        )
    ]

    model = build_model(
        model_name,
        num_classes=num_classes
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    _, _, test_loader = create_dataloaders(
        batch_size=16,
        augment=False
    )

    all_labels = []

    all_predictions = []

    all_confidences = []

    with torch.inference_mode():

        for features, labels in test_loader:

            features = features.to(device)

            logits = model(features)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            confidence, predictions = (
                probabilities.max(dim=1)
            )

            all_labels.extend(
                labels.tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_confidences.extend(
                confidence.cpu().tolist()
            )

    labels = list(range(num_classes))

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_precision = precision_score(
        all_labels,
        all_predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        all_labels,
        all_predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=labels,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=labels,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=labels
    )

    output_dir = RESULTS_DIR / model_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save classification report
    pd.DataFrame(report).transpose().to_csv(
        output_dir / "classification_report.csv"
    )

    # Save confusion matrix
    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )

    ax.set_title(
        f"{model_name} - Test Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # Save individual test predictions
    predictions_df = test_loader.dataset.df.copy()

    predictions_df["predicted_class_id"] = (
        all_predictions
    )

    predictions_df["predicted_label"] = [
        class_names[i]
        for i in all_predictions
    ]

    predictions_df["confidence"] = (
        all_confidences
    )

    predictions_df["correct"] = (
        np.array(all_labels)
        == np.array(all_predictions)
    )

    predictions_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )

    # Benchmark single-sample model inference
    sample, _ = test_loader.dataset[0]

    sample = sample.unsqueeze(0).to(device)

    with torch.inference_mode():

        for _ in range(20):

            model(sample)

        synchronize(device)

        start = time.perf_counter()

        for _ in range(100):

            model(sample)

        synchronize(device)

        elapsed = time.perf_counter() - start

    latency_ms = elapsed * 1000 / 100

    summary = {
        "model": model_name,

        "parameters": count_parameters(model),

        "best_epoch": checkpoint["epoch"],

        "validation_macro_f1": (
            checkpoint["val_macro_f1"]
        ),

        "test_accuracy": accuracy,

        "macro_precision": macro_precision,

        "macro_recall": macro_recall,

        "macro_f1": macro_f1,

        "weighted_f1": weighted_f1,

        "correct_predictions": int(
            np.sum(
                np.array(all_labels)
                == np.array(all_predictions)
            )
        ),

        "test_samples": len(all_labels),

        "model_latency_ms": latency_ms,

        "device": str(device)
    }

    with open(
        output_dir / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 55)

    print(f"MODEL: {model_name}")

    print("=" * 55)

    print(f"Test accuracy: {accuracy:.2%}")
    print(f"Macro precision: {macro_precision:.4f}")
    print(f"Macro recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Model latency: {latency_ms:.3f} ms")

    print("\nClassification report:\n")

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=labels,
            target_names=class_names,
            zero_division=0
        )
    )

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "lstm",
            "bilstm_attention",
            "transformer",
            "all"
        ],
        default="all"
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model_names = (
        [
            "lstm",
            "bilstm_attention",
            "transformer"
        ]
        if args.model == "all"
        else [args.model]
    )

    summaries = []

    for model_name in model_names:

        summary = evaluate_model(
            model_name,
            device
        )

        summaries.append(summary)

    comparison = pd.DataFrame(summaries)

    comparison = comparison.sort_values(
        "validation_macro_f1",
        ascending=False
    )

    comparison_path = (
        RESULTS_DIR / "model_comparison.csv"
        if args.model == "all"
        else RESULTS_DIR / f"{args.model}_evaluation.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print("\nMODEL COMPARISON")
    print("=" * 65)

    columns = [
        "model",
        "parameters",
        "validation_macro_f1",
        "test_accuracy",
        "macro_f1",
        "model_latency_ms"
    ]

    print(
        comparison[columns].to_string(
            index=False
        )
    )

    print(
        "\nPreferred model based on validation F1: "
        f"{comparison.iloc[0]['model']}"
    )


if __name__ == "__main__":
    main()
