
from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

from dataset import SignLanguageDataset

from models import (
    build_model,
    count_parameters
)

from train import (
    set_seed,
    calculate_class_weights,
    run_epoch,
    plot_history
)

from features import (
    FEATURE_DIM,
    SEQUENCE_LENGTH
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

GROUPED_DIR = (
    PROJECT_ROOT / "results" / "grouped_cv"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints" / "grouped_cv"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 42
NUM_FOLDS = 2


# =====================================================
# 1. DATALOADERS
# =====================================================

def create_fold_loaders(fold, batch_size, seed):

    fold_dir = GROUPED_DIR / f"fold_{fold}"

    train_path = fold_dir / "train.csv"

    val_path = fold_dir / "val.csv"

    train_dataset = SignLanguageDataset(
        train_path,
        augment=True
    )

    val_dataset = SignLanguageDataset(
        val_path,
        augment=False
    )

    train_groups = set(
        train_dataset.df["recording_group"]
    )

    val_groups = set(
        val_dataset.df["recording_group"]
    )

    if train_groups & val_groups:

        raise ValueError(
            "Recording group leakage detected."
        )

    train_videos = set(
        train_dataset.df["video_path"]
    )

    val_videos = set(
        val_dataset.df["video_path"]
    )

    if train_videos & val_videos:

        raise ValueError(
            "Video leakage detected."
        )

    generator = torch.Generator()

    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader


# =====================================================
# 2. EVALUATE SELECTED CHECKPOINT
# =====================================================

def evaluate_fold(
    model,
    val_loader,
    device,
    class_mapping,
    output_dir
):

    model.eval()

    actual = []
    predicted = []
    confidence = []

    with torch.inference_mode():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)

            logits = model(inputs)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            scores, predictions = (
                probabilities.max(dim=1)
            )

            actual.extend(labels.numpy())

            predicted.extend(
                predictions.cpu().numpy()
            )

            confidence.extend(
                scores.cpu().numpy()
            )

    class_names = [
        name.split("/")[-1]
        for name, class_id in sorted(
            class_mapping.items(),
            key=lambda item: item[1]
        )
    ]

    labels = list(range(len(class_names)))

    accuracy = accuracy_score(
        actual,
        predicted
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        labels=labels,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        actual,
        predicted,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        output_dir / "classification_report.csv"
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=labels
    )

    pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    predictions_df = (
        val_loader.dataset.df.copy()
    )

    predictions_df["actual_class_id"] = actual

    predictions_df["predicted_class_id"] = predicted

    predictions_df["predicted_label"] = [
        class_names[i] for i in predicted
    ]

    predictions_df["confidence"] = confidence

    predictions_df["correct"] = (
        np.asarray(actual)
        == np.asarray(predicted)
    )

    predictions_df.to_csv(
        output_dir / "validation_predictions.csv",
        index=False
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            actual,
            predicted,
            labels=labels,
            target_names=class_names,
            zero_division=0
        )
    )

    return accuracy, macro_f1, predictions_df


# =====================================================
# 3. TRAIN ONE FOLD
# =====================================================

def train_fold(
    model_name,
    fold,
    class_mapping,
    device,
    args
):

    seed = SEED + fold

    set_seed(seed)

    num_classes = len(class_mapping)

    output_dir = (
        GROUPED_DIR
        / model_name
        / f"fold_{fold}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"{model_name}_fold_{fold}_best.pt"
    )

    train_loader, val_loader = (
        create_fold_loaders(
            fold,
            args.batch_size,
            seed
        )
    )

    model = build_model(
        model_name,
        num_classes=num_classes
    ).to(device)

    class_weights = calculate_class_weights(
        train_loader,
        num_classes
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    )

    best_f1 = -1.0
    best_loss = float("inf")

    patience_counter = 0

    history = []

    start_time = time.perf_counter()

    print("\n" + "=" * 65)

    print(
        f"MODEL: {model_name} | "
        f"GROUPED FOLD: {fold}"
    )

    print("=" * 65)

    print(
        "Training samples:",
        len(train_loader.dataset)
    )

    print(
        "Validation samples:",
        len(val_loader.dataset)
    )

    print(
        "Training groups:",
        sorted(
            train_loader.dataset.df[
                "recording_group"
            ].unique()
        )
    )

    print(
        "Validation groups:",
        sorted(
            val_loader.dataset.df[
                "recording_group"
            ].unique()
        )
    )

    print(
        "Parameters:",
        count_parameters(model)
    )

    for epoch in range(1, args.epochs + 1):

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            num_classes,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            num_classes
        )

        learning_rate = (
            optimizer.param_groups[0]["lr"]
        )

        scheduler.step(
            val_metrics["loss"]
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": learning_rate
        })

        improved = (
            val_metrics["macro_f1"] > best_f1
            or (
                val_metrics["macro_f1"] == best_f1
                and val_metrics["loss"] < best_loss
            )
        )

        if improved:

            best_f1 = val_metrics["macro_f1"]

            best_loss = val_metrics["loss"]

            patience_counter = 0

            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict":
                        model.state_dict(),
                    "num_classes": num_classes,
                    "class_mapping": class_mapping,
                    "feature_dim": FEATURE_DIM,
                    "sequence_length": SEQUENCE_LENGTH,
                    "fold": fold,
                    "epoch": epoch,
                    "val_accuracy":
                        float(val_metrics["accuracy"]),
                    "val_macro_f1":
                        float(val_metrics["macro_f1"]),
                    "val_loss":
                        float(val_metrics["loss"]),
                    "seed": seed
                },
                checkpoint_path
            )

        else:

            patience_counter += 1

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train loss: "
            f"{train_metrics['loss']:.4f} | "
            f"Train acc: "
            f"{train_metrics['accuracy']:.2%} | "
            f"Val loss: "
            f"{val_metrics['loss']:.4f} | "
            f"Val acc: "
            f"{val_metrics['accuracy']:.2%} | "
            f"Val F1: "
            f"{val_metrics['macro_f1']:.4f}"
            + (" | BEST" if improved else "")
        )

        if patience_counter >= args.patience:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    training_seconds = (
        time.perf_counter() - start_time
    )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        output_dir / "history.csv",
        index=False
    )

    plot_history(
        history_df,
        output_dir
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    accuracy, macro_f1, predictions_df = (
        evaluate_fold(
            model,
            val_loader,
            device,
            class_mapping,
            output_dir
        )
    )

    predictions_df["fold"] = fold

    summary = {
        "model": model_name,
        "fold": fold,
        "parameters": count_parameters(model),
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "best_epoch": checkpoint["epoch"],
        "val_accuracy": float(accuracy),
        "val_macro_f1": float(macro_f1),
        "val_loss": checkpoint["val_loss"],
        "training_seconds": training_seconds
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nFOLD COMPLETE")

    print(f"Accuracy: {accuracy:.2%}")

    print(f"Macro F1: {macro_f1:.4f}")

    print(
        f"Best epoch: {checkpoint['epoch']}"
    )

    return summary, predictions_df


# =====================================================
# 4. SUMMARIZE RESULTS
# =====================================================

def summarize_results(
    results,
    prediction_frames,
    model_name,
    num_classes
):

    df = pd.DataFrame(results)

    output_dir = GROUPED_DIR / model_name

    df.to_csv(
        output_dir / "fold_results.csv",
        index=False
    )

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    if predictions["video_path"].duplicated().any():

        raise ValueError(
            "Duplicate out-of-fold predictions."
        )

    manifest = pd.read_csv(
        METADATA_DIR / "grouped_manifest.csv"
    )

    if set(predictions["video_path"]) != set(
        manifest["video_path"]
    ):

        raise ValueError(
            "Incomplete out-of-fold coverage."
        )

    predictions.to_csv(
        output_dir / "out_of_fold_predictions.csv",
        index=False
    )

    pooled_accuracy = accuracy_score(
        predictions["actual_class_id"],
        predictions["predicted_class_id"]
    )

    pooled_f1 = f1_score(
        predictions["actual_class_id"],
        predictions["predicted_class_id"],
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0
    )

    group_accuracy = predictions.groupby(
        "recording_group"
    )["correct"].agg(
        ["count", "sum", "mean"]
    )

    group_accuracy.columns = [
        "samples",
        "correct",
        "accuracy"
    ]

    group_accuracy.to_csv(
        output_dir / "group_accuracy.csv"
    )

    class_accuracy = predictions.groupby(
        "label"
    )["correct"].agg(
        ["count", "sum", "mean"]
    )

    class_accuracy.columns = [
        "samples",
        "correct",
        "accuracy"
    ]

    class_accuracy.to_csv(
        output_dir / "class_accuracy.csv"
    )

    summary = {
        "model": model_name,
        "folds": len(df),
        "mean_accuracy":
            float(df["val_accuracy"].mean()),
        "std_accuracy":
            float(df["val_accuracy"].std(ddof=0)),
        "mean_macro_f1":
            float(df["val_macro_f1"].mean()),
        "std_macro_f1":
            float(df["val_macro_f1"].std(ddof=0)),
        "pooled_accuracy":
            float(pooled_accuracy),
        "pooled_macro_f1":
            float(pooled_f1),
        "mean_group_accuracy":
            float(group_accuracy["accuracy"].mean()),
        "median_best_epoch":
            float(df["best_epoch"].median()),
        "total_training_seconds":
            float(df["training_seconds"].sum()),
        "signer_independence_verified": False
    }

    with open(
        output_dir / "grouped_cv_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 65)

    print("FINAL GROUPED CV RESULTS")

    print("=" * 65)

    print(df.to_string(index=False))

    print(
        f"\nMean accuracy: "
        f"{summary['mean_accuracy']:.2%}"
    )

    print(
        f"Accuracy standard deviation: "
        f"{summary['std_accuracy']:.2%}"
    )

    print(
        f"Mean macro F1: "
        f"{summary['mean_macro_f1']:.4f}"
    )

    print(
        f"Pooled accuracy: "
        f"{pooled_accuracy:.2%}"
    )

    print(
        f"Pooled macro F1: "
        f"{pooled_f1:.4f}"
    )

    print("\nACCURACY BY RECORDING GROUP")

    print(group_accuracy)

    print("\nACCURACY BY CLASS")

    print(class_accuracy)

    print("\nResults saved to:", output_dir)


# =====================================================
# 5. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "lstm",
            "bilstm_attention",
            "transformer"
        ],
        default="bilstm_attention"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=15
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    with open(
        METADATA_DIR / "class_mapping.json",
        encoding="utf-8"
    ) as file:

        class_mapping = json.load(file)

    results = []

    prediction_frames = []

    for fold in range(1, NUM_FOLDS + 1):

        summary, predictions = train_fold(
            args.model,
            fold,
            class_mapping,
            device,
            args
        )

        results.append(summary)

        prediction_frames.append(predictions)

    summarize_results(
        results,
        prediction_frames,
        args.model,
        len(class_mapping)
    )


if __name__ == "__main__":
    main()
