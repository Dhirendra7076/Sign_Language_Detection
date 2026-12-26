
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

from dataset import SignLanguageDataset

from models import build_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" / "final_model.pt"
)

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

OUTPUT_DIR = PROJECT_ROOT / "results" / "final_model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    class_mapping = checkpoint["class_mapping"]

    num_classes = checkpoint["num_classes"]

    class_names = [
        name.split("/")[-1]
        for name, index in sorted(
            class_mapping.items(),
            key=lambda item: item[1]
        )
    ]

    with open(
        METADATA_DIR / "class_mapping.json",
        encoding="utf-8"
    ) as file:

        current_mapping = json.load(file)

    if current_mapping != class_mapping:
        raise ValueError("Class mapping mismatch.")

    model = build_model(
        checkpoint["model_name"],
        num_classes=num_classes
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    dataset = SignLanguageDataset(
        METADATA_DIR / "test.csv",
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False
    )

    actual = []
    predicted = []
    confidences = []

    with torch.inference_mode():

        for features, labels in loader:

            logits = model(features.to(device))

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            confidence, predictions = (
                probabilities.max(dim=1)
            )

            actual.extend(labels.tolist())

            predicted.extend(
                predictions.cpu().tolist()
            )

            confidences.extend(
                confidence.cpu().tolist()
            )

    class_ids = list(range(num_classes))

    accuracy = accuracy_score(actual, predicted)

    macro_f1 = f1_score(
        actual,
        predicted,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        actual,
        predicted,
        labels=class_ids,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        actual,
        predicted,
        labels=class_ids,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).T.to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    cm = confusion_matrix(
        actual,
        predicted,
        labels=class_ids
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    ).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )

    ax.set_title("Final Model - Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    predictions_df = dataset.df.copy()

    predictions_df["predicted_class_id"] = predicted

    predictions_df["predicted_label"] = [
        class_names[i] for i in predicted
    ]

    predictions_df["confidence"] = confidences

    predictions_df["correct"] = (
        np.array(actual) == np.array(predicted)
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    summary = {
        "model": checkpoint["model_name"],
        "training_samples": checkpoint["training_samples"],
        "test_samples": len(actual),
        "test_accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "correct_predictions": int(
            np.sum(
                np.array(actual) == np.array(predicted)
            )
        )
    }

    with open(
        OUTPUT_DIR / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nFINAL MODEL EVALUATION")
    print("=" * 55)

    print(f"Model: {checkpoint['model_name']}")
    print(f"Test accuracy: {accuracy:.2%}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print(
        f"Correct predictions: "
        f"{summary['correct_predictions']}/{len(actual)}"
    )

    print("\nClassification report:\n")

    print(
        classification_report(
            actual,
            predicted,
            labels=class_ids,
            target_names=class_names,
            zero_division=0
        )
    )


if __name__ == "__main__":
    main()
