import os
import sys
import faulthandler

faulthandler.enable()


from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from dataset_v2 import (
    create_grouped_dataloaders_v2
)

from features_v2 import (
    FEATURE_CONFIGS,
    SEQUENCE_LENGTH
)

from augmentation import (
    AUGMENTATION_PROFILES
)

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


# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

RESULTS_DIR = PROJECT_ROOT / "results" / "grouped_cv_v2"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "grouped_cv_v2"

BASE_SEED = 42

NUM_FOLDS = 2


# =====================================================
# 2. CLASS MAPPING
# =====================================================

def load_class_mapping():

    path = METADATA_DIR / "class_mapping.json"

    with open(path, "r", encoding="utf-8") as file:

        mapping = json.load(file)

    class_ids = sorted(
        int(value)
        for value in mapping.values()
    )

    if class_ids != list(range(len(mapping))):

        raise ValueError(
            "Class IDs must be contiguous."
        )

    return mapping


def get_class_names(class_mapping):

    ordered = sorted(
        class_mapping.items(),
        key=lambda item: int(item[1])
    )

    return [
        name.split("/")[-1]
        for name, _ in ordered
    ]


# =====================================================
# 3. VALIDATION PREDICTIONS
# =====================================================

def evaluate_fold(
    model,
    loader,
    device,
    class_mapping,
    output_dir
):

    model.eval()

    all_labels = []
    all_predictions = []
    all_confidences = []
    all_probabilities = []

    with torch.inference_mode():

        for features, labels in loader:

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
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_confidences.extend(
                confidence.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    labels = np.asarray(all_labels)

    predictions = np.asarray(all_predictions)

    probabilities = np.asarray(
        all_probabilities
    )

    class_names = get_class_names(
        class_mapping
    )

    class_ids = list(
        range(len(class_names))
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    # Classification report.

    report = classification_report(

        labels,

        predictions,

        labels=class_ids,

        target_names=class_names,

        output_dict=True,

        zero_division=0

    )

    pd.DataFrame(report).T.to_csv(
        output_dir / "classification_report.csv"
    )

    # Confusion matrix.

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=class_ids
    )

    pd.DataFrame(

        matrix,

        index=class_names,

        columns=class_names

    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    display = ConfusionMatrixDisplay(

        confusion_matrix=matrix,

        display_labels=class_names

    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=150
    )

    plt.close(fig)

    # Store individual predictions.

    predictions_df = (
        loader.dataset.df.copy()
    )

    assert len(predictions_df) == len(labels)

    predictions_df["actual_class_id"] = labels

    predictions_df["predicted_class_id"] = (
        predictions
    )

    predictions_df["predicted_label"] = [

        class_names[index]

        for index in predictions

    ]

    predictions_df["confidence"] = (
        all_confidences
    )

    predictions_df["correct"] = (
        labels == predictions
    )

    for class_id, name in enumerate(class_names):

        predictions_df[f"prob_{name}"] = (
            probabilities[:, class_id]
        )

    predictions_df.to_csv(

        output_dir / "validation_predictions.csv",

        index=False

    )

    return accuracy, macro_f1, predictions_df


# =====================================================
# 4. TRAIN ONE FOLD
# =====================================================

def train_fold(
    fold,
    args,
    class_mapping,
    device
):

    seed = BASE_SEED + fold

    set_seed(seed)

    num_classes = len(class_mapping)

    input_dim = FEATURE_CONFIGS[
        args.feature_config
    ]

    output_dir = (

        RESULTS_DIR

        / args.experiment

        / f"fold_{fold}"

    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_dir = (

        CHECKPOINT_DIR

        / args.experiment

    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (

        checkpoint_dir

        / f"fold_{fold}_best.pt"

    )

    train_loader, val_loader = (
        create_grouped_dataloaders_v2(

            fold=fold,

            batch_size=args.batch_size,

            feature_config=args.feature_config,

            augmentation_profile=args.augmentation,

            num_workers=0,

            seed=seed

        )
    )

    model = build_model(

        args.model,

        num_classes=num_classes,

        input_dim=input_dim

    ).to(device)

    parameters = count_parameters(model)

    class_weights = calculate_class_weights(
        train_loader,
        num_classes
    )

    class_weights = torch.as_tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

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

    best_epoch = 0

    patience_counter = 0

    history = []

    start_time = time.perf_counter()

    print("\n" + "=" * 70)

    print("EXPERIMENT:", args.experiment)

    print("FOLD:", fold)

    print("MODEL:", args.model)

    print("FEATURES:", args.feature_config)

    print("INPUT DIMENSION:", input_dim)

    print("AUGMENTATION:", args.augmentation)

    print("PARAMETERS:", f"{parameters:,}")

    print("TRAIN SAMPLES:", len(train_loader.dataset))

    print("VAL SAMPLES:", len(val_loader.dataset))

    print("=" * 70)

    for epoch in range(1, args.epochs + 1):

        train_metrics = run_epoch(

            model,

            train_loader,

            criterion,

            device,

            num_classes,

            optimizer=optimizer

        )

        val_metrics = run_epoch(

            model,

            val_loader,

            criterion,

            device,

            num_classes

        )

        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(
            val_metrics["loss"]
        )

        record = {

            "epoch": epoch,

            "train_loss": train_metrics["loss"],

            "train_accuracy": train_metrics["accuracy"],

            "train_macro_f1": train_metrics["macro_f1"],

            "val_loss": val_metrics["loss"],

            "val_accuracy": val_metrics["accuracy"],

            "val_macro_f1": val_metrics["macro_f1"],

            "learning_rate": current_lr

        }

        history.append(record)

        current_f1 = val_metrics["macro_f1"]

        current_loss = val_metrics["loss"]

        improved = (

            current_f1 > best_f1 + 1e-8

            or (

                abs(current_f1 - best_f1) <= 1e-8

                and current_loss < best_loss

            )

        )

        if improved:

            best_f1 = current_f1

            best_loss = current_loss

            best_epoch = epoch

            patience_counter = 0

            checkpoint = {

                "model_name": args.model,

                "model_state_dict": model.state_dict(),

                "num_classes": num_classes,

                "class_mapping": class_mapping,

                "feature_config": args.feature_config,

                "feature_dim": input_dim,

                "sequence_length": SEQUENCE_LENGTH,

                "augmentation_profile": args.augmentation,

                "experiment": args.experiment,

                "fold": fold,

                "epoch": epoch,

                "val_accuracy": val_metrics["accuracy"],

                "val_macro_f1": current_f1,

                "val_loss": current_loss,

                "seed": seed

            }

            torch.save(
                checkpoint,
                checkpoint_path
            )

        else:

            patience_counter += 1

        print(

            f"Epoch {epoch:03d}/{args.epochs} | "

            f"Train Loss: {train_metrics['loss']:.4f} | "

            f"Train Acc: {train_metrics['accuracy']:.4f} | "

            f"Val Loss: {current_loss:.4f} | "

            f"Val Acc: {val_metrics['accuracy']:.4f} | "

            f"Val F1: {current_f1:.4f} | "

            f"{'*' if improved else ''}"

        )

        if patience_counter >= args.patience:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    if device.type == "cuda":

        torch.cuda.synchronize()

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

    # Restore the best checkpoint.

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

    predictions_df["experiment"] = (
        args.experiment
    )

    summary = {

        "experiment": args.experiment,

        "model": args.model,

        "feature_config": args.feature_config,

        "feature_dim": input_dim,

        "augmentation": args.augmentation,

        "fold": fold,

        "parameters": parameters,

        "train_samples": len(train_loader.dataset),

        "val_samples": len(val_loader.dataset),

        "best_epoch": best_epoch,

        "epochs_completed": len(history),

        "val_accuracy": float(accuracy),

        "val_macro_f1": float(macro_f1),

        "val_loss": float(checkpoint["val_loss"]),

        "training_seconds": training_seconds,

        "seed": seed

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

    print("Best epoch:", best_epoch)

    print(f"Accuracy: {accuracy:.4f}")

    print(f"Macro F1: {macro_f1:.4f}")

    return summary, predictions_df


# =====================================================
# 5. SUMMARIZE BOTH FOLDS
# =====================================================

def summarize_results(
    fold_results,
    prediction_frames,
    args,
    class_mapping
):

    output_dir = (
        RESULTS_DIR / args.experiment
    )

    results_df = pd.DataFrame(
        fold_results
    )

    results_df.to_csv(

        output_dir / "fold_results.csv",

        index=False

    )

    predictions = pd.concat(

        prediction_frames,

        ignore_index=True

    )

    # Each original recording must appear
    # exactly once in validation.

    if predictions["video_path"].duplicated().any():

        raise ValueError(
            "Duplicate out-of-fold predictions."
        )

    grouped_manifest = pd.read_csv(

        METADATA_DIR / "grouped_manifest.csv"

    )

    if set(predictions["video_path"]) != set(

        grouped_manifest["video_path"]

    ):

        raise ValueError(
            "Incomplete out-of-fold coverage."
        )

    predictions.to_csv(

        output_dir / "out_of_fold_predictions.csv",

        index=False

    )

    labels = predictions[
        "actual_class_id"
    ].to_numpy()

    predicted = predictions[
        "predicted_class_id"
    ].to_numpy()

    class_ids = list(
        range(len(class_mapping))
    )

    class_names = get_class_names(
        class_mapping
    )

    pooled_accuracy = accuracy_score(
        labels,
        predicted
    )

    pooled_macro_f1 = f1_score(

        labels,

        predicted,

        labels=class_ids,

        average="macro",

        zero_division=0

    )

    # Per-class results.

    class_accuracy = predictions.groupby(

        "label"

    )["correct"].agg(

        samples="count",

        correct="sum",

        accuracy="mean"

    )

    class_accuracy.to_csv(

        output_dir / "class_accuracy.csv"

    )

    # Per-recording-group results.

    group_accuracy = predictions.groupby(

        "recording_group"

    )["correct"].agg(

        samples="count",

        correct="sum",

        accuracy="mean"

    )

    group_accuracy.to_csv(

        output_dir / "group_accuracy.csv"

    )

    # Pooled classification report.

    report = classification_report(

        labels,

        predicted,

        labels=class_ids,

        target_names=class_names,

        output_dict=True,

        zero_division=0

    )

    pd.DataFrame(report).T.to_csv(

        output_dir / "classification_report.csv"

    )

    matrix = confusion_matrix(

        labels,

        predicted,

        labels=class_ids

    )

    pd.DataFrame(

        matrix,

        index=class_names,

        columns=class_names

    ).to_csv(

        output_dir / "confusion_matrix.csv"

    )

    # Confidence diagnostics.

    correct = predictions[
        predictions["correct"]
    ]

    incorrect = predictions[
        ~predictions["correct"]
    ]

    high_confidence_errors = int(

        (incorrect["confidence"] >= 0.9).sum()

    )

    summary = {

        "experiment": args.experiment,

        "model": args.model,

        "feature_config": args.feature_config,

        "feature_dim": FEATURE_CONFIGS[
            args.feature_config
        ],

        "augmentation": args.augmentation,

        "parameters": int(
            results_df["parameters"].iloc[0]
        ),

        "folds": NUM_FOLDS,

        "samples": len(predictions),

        "mean_accuracy": float(
            results_df["val_accuracy"].mean()
        ),

        "std_accuracy": float(
            results_df["val_accuracy"].std(ddof=0)
        ),

        "mean_macro_f1": float(
            results_df["val_macro_f1"].mean()
        ),

        "std_macro_f1": float(
            results_df["val_macro_f1"].std(ddof=0)
        ),

        "pooled_accuracy": float(
            pooled_accuracy
        ),

        "pooled_macro_f1": float(
            pooled_macro_f1
        ),

        "mean_group_accuracy": float(
            group_accuracy["accuracy"].mean()
        ),

        "median_best_epoch": float(
            results_df["best_epoch"].median()
        ),

        "mean_correct_confidence": (

            float(correct["confidence"].mean())

            if len(correct) else None

        ),

        "mean_incorrect_confidence": (

            float(incorrect["confidence"].mean())

            if len(incorrect) else None

        ),

        "high_confidence_errors": (
            high_confidence_errors
        ),

        "total_training_seconds": float(

            results_df["training_seconds"].sum()

        ),

        "signer_independence_verified": False,

        "validation_used_for_model_selection": True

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

    print("\n" + "=" * 70)

    print("FINAL GROUPED CV RESULTS")

    print("=" * 70)

    print("Experiment:", args.experiment)

    print(
        f"Pooled accuracy: {pooled_accuracy:.4f}"
    )

    print(
        f"Pooled macro F1: {pooled_macro_f1:.4f}"
    )

    print(
        f"Mean fold accuracy: "
        f"{summary['mean_accuracy']:.4f}"
    )

    print(
        f"Mean fold macro F1: "
        f"{summary['mean_macro_f1']:.4f}"
    )

    print(
        "High-confidence errors:",
        high_confidence_errors
    )

    print("\nACCURACY BY CLASS")

    print(class_accuracy)

    print("\nACCURACY BY RECORDING GROUP")

    print(group_accuracy)

    return summary


# =====================================================
# 6. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--experiment",

        required=True

    )

    parser.add_argument(

        "--model",

        default="bilstm_attention",

        choices=[
            "lstm",
            "bilstm_attention",
            "transformer"
        ]

    )

    parser.add_argument(

        "--feature-config",

        default="v2_c",

        choices=list(FEATURE_CONFIGS)

    )

    parser.add_argument(

        "--augmentation",

        default="full",

        choices=list(AUGMENTATION_PROFILES)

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

    if args.epochs < 1 or args.patience < 1:

        raise ValueError(
            "Epochs and patience must be positive."
        )

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"

    )

    print("Device:", device)

    class_mapping = load_class_mapping()

    fold_results = []

    prediction_frames = []

    for fold in range(1, NUM_FOLDS + 1):

        result, predictions = train_fold(

            fold,

            args,

            class_mapping,

            device

        )

        fold_results.append(result)

        prediction_frames.append(predictions)

    summarize_results(

        fold_results,

        prediction_frames,

        args,

        class_mapping

    )


if __name__ == "__main__":

    main()

    # Synchronize all pending GPU operations.
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Release plotting resources.
    plt.close("all")

    print("\nExperiment completed successfully.")

    # Ensure terminal output is written.
    sys.stdout.flush()
    sys.stderr.flush()

    # Workaround for Windows native shutdown crash.
    if os.name == "nt":
        os._exit(0)
