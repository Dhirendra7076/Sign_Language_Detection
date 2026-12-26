
from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from sklearn.model_selection import StratifiedKFold

from dataset import SignLanguageDataset

from models import build_model, count_parameters

from train import (
    set_seed,
    calculate_class_weights,
    run_epoch,
    plot_history
)

from features import FEATURE_DIM, SEQUENCE_LENGTH


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

CV_DIR = PROJECT_ROOT / "results" / "cross_validation"

CV_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_FOLDS = 5


# ==================================================
# CREATE CROSS-VALIDATION SPLITS
# ==================================================

def create_cv_splits():

    train_df = pd.read_csv(
        METADATA_DIR / "train.csv"
    )

    val_df = pd.read_csv(
        METADATA_DIR / "val.csv"
    )

    test_df = pd.read_csv(
        METADATA_DIR / "test.csv"
    )

    development_df = pd.concat(
        [train_df, val_df],
        ignore_index=True
    )

    assert development_df["video_path"].is_unique

    assert set(
        development_df["video_path"]
    ).isdisjoint(
        set(test_df["video_path"])
    )

    development_df.to_csv(
        CV_DIR / "development.csv",
        index=False
    )

    labels = development_df[
        "class_id"
    ].to_numpy()

    skf = StratifiedKFold(
        n_splits=NUM_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    fold_paths = []

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(development_df, labels),
        start=1
    ):

        fold_dir = CV_DIR / f"fold_{fold}"

        fold_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        fold_train = development_df.iloc[
            train_idx
        ].copy()

        fold_val = development_df.iloc[
            val_idx
        ].copy()

        fold_train["split"] = "train"
        fold_val["split"] = "val"

        train_path = fold_dir / "train.csv"
        val_path = fold_dir / "val.csv"

        fold_train.to_csv(
            train_path,
            index=False
        )

        fold_val.to_csv(
            val_path,
            index=False
        )

        fold_paths.append(
            (train_path, val_path)
        )

        print(
            f"Fold {fold}: "
            f"Train={len(fold_train)}, "
            f"Validation={len(fold_val)}"
        )

    return fold_paths


# ==================================================
# CREATE FOLD DATALOADERS
# ==================================================

def create_fold_loaders(
    train_path,
    val_path,
    batch_size,
    seed
):

    train_dataset = SignLanguageDataset(
        train_path,
        augment=True
    )

    val_dataset = SignLanguageDataset(
        val_path,
        augment=False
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


# ==================================================
# TRAIN ONE FOLD
# ==================================================

def train_fold(
    model_name,
    fold,
    train_path,
    val_path,
    class_mapping,
    device,
    args
):

    seed = SEED + fold

    set_seed(seed)

    num_classes = len(class_mapping)

    output_dir = (
        CV_DIR / model_name / f"fold_{fold}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_dir = (
        PROJECT_ROOT / "checkpoints"
        / "cross_validation" / model_name
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (
        checkpoint_dir / f"fold_{fold}_best.pt"
    )

    train_loader, val_loader = (
        create_fold_loaders(
            train_path,
            val_path,
            args.batch_size,
            seed
        )
    )

    # Fresh model for every fold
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
    best_accuracy = 0.0
    best_epoch = 0

    patience_counter = 0

    history = []

    start_time = time.perf_counter()

    print("\n" + "=" * 65)

    print(
        f"MODEL: {model_name} | "
        f"FOLD: {fold}/{NUM_FOLDS}"
    )

    print("=" * 65)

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

        scheduler.step(
            val_metrics["loss"]
        )

        history.append({
            "epoch": epoch,

            "train_loss": train_metrics["loss"],

            "train_accuracy": train_metrics["accuracy"],

            "train_macro_f1": train_metrics["macro_f1"],

            "val_loss": val_metrics["loss"],

            "val_accuracy": val_metrics["accuracy"],

            "val_macro_f1": val_metrics["macro_f1"],

            "learning_rate": optimizer.param_groups[0]["lr"]
        })

        improved = (
            val_metrics["macro_f1"] > best_f1 + 1e-8

            or (
                abs(
                    val_metrics["macro_f1"] - best_f1
                ) <= 1e-8

                and val_metrics["loss"] < best_loss - 1e-6
            )
        )

        if improved:

            best_f1 = val_metrics["macro_f1"]

            best_accuracy = val_metrics["accuracy"]

            best_loss = val_metrics["loss"]

            best_epoch = epoch

            patience_counter = 0

            torch.save({

                "model_name": model_name,

                "model_state_dict": model.state_dict(),

                "num_classes": num_classes,

                "class_mapping": class_mapping,

                "feature_dim": FEATURE_DIM,

                "sequence_length": SEQUENCE_LENGTH,

                "fold": fold,

                "epoch": best_epoch,

                "val_accuracy": best_accuracy,

                "val_macro_f1": best_f1,

                "val_loss": best_loss,

                "seed": seed

            }, checkpoint_path)

        else:

            patience_counter += 1

        marker = " | BEST" if improved else ""

        print(
            f"Epoch {epoch:03d} | "
            f"Train Acc: {train_metrics['accuracy']:.2%} | "
            f"Val Acc: {val_metrics['accuracy']:.2%} | "
            f"Val F1: {val_metrics['macro_f1']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f}"
            f"{marker}"
        )

        if patience_counter >= args.patience:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    pd.DataFrame(history).to_csv(
        output_dir / "history.csv",
        index=False
    )

    plot_history(history, output_dir)

    summary = {

        "model": model_name,

        "fold": fold,

        "parameters": count_parameters(model),

        "train_samples": len(train_loader.dataset),

        "val_samples": len(val_loader.dataset),

        "best_epoch": best_epoch,

        "val_accuracy": best_accuracy,

        "val_macro_f1": best_f1,

        "val_loss": best_loss,

        "training_seconds": (
            time.perf_counter() - start_time
        )
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nFOLD COMPLETE")

    print(f"Best epoch: {best_epoch}")

    print(f"Validation accuracy: {best_accuracy:.2%}")

    print(f"Validation macro F1: {best_f1:.4f}")

    return summary


# ==================================================
# SUMMARIZE CROSS-VALIDATION RESULTS
# ==================================================

def summarize_results(results):

    df = pd.DataFrame(results)

    df.to_csv(
        CV_DIR / "fold_results.csv",
        index=False
    )

    comparison = df.groupby("model").agg(

        parameters=("parameters", "first"),

        mean_accuracy=("val_accuracy", "mean"),

        std_accuracy=(
            "val_accuracy",
            lambda x: x.std(ddof=0)
        ),

        mean_macro_f1=("val_macro_f1", "mean"),

        std_macro_f1=(
            "val_macro_f1",
            lambda x: x.std(ddof=0)
        ),

        mean_loss=("val_loss", "mean"),

        median_best_epoch=("best_epoch", "median"),

        total_training_seconds=(
            "training_seconds", "sum"
        )

    ).reset_index()

    comparison = comparison.sort_values(
        ["mean_macro_f1", "std_macro_f1", "parameters"],
        ascending=[False, True, True]
    )

    comparison.to_csv(
        CV_DIR / "cv_comparison.csv",
        index=False
    )

    # Plot mean accuracy with standard deviation

    plt.figure(figsize=(10, 6))

    plt.bar(
        comparison["model"],
        comparison["mean_accuracy"] * 100,
        yerr=comparison["std_accuracy"] * 100,
        capsize=6
    )

    plt.ylabel("Validation accuracy (%)")

    plt.title(
        "5-Fold Cross-Validation: Accuracy"
    )

    plt.ylim(0, 110)

    plt.tight_layout()

    plt.savefig(
        CV_DIR / "accuracy_comparison.png",
        dpi=150
    )

    plt.close()

    # Plot macro F1 comparison

    plt.figure(figsize=(10, 6))

    plt.bar(
        comparison["model"],
        comparison["mean_macro_f1"],
        yerr=comparison["std_macro_f1"],
        capsize=6
    )

    plt.ylabel("Macro F1")

    plt.title(
        "5-Fold Cross-Validation: Macro F1"
    )

    plt.ylim(0, 1.1)

    plt.tight_layout()

    plt.savefig(
        CV_DIR / "f1_comparison.png",
        dpi=150
    )

    plt.close()

    print("\n" + "=" * 80)

    print("FINAL CROSS-VALIDATION COMPARISON")

    print("=" * 80)

    print(
        comparison.to_string(index=False)
    )

    print(
        "\nPreferred architecture: "
        f"{comparison.iloc[0]['model']}"
    )


# ==================================================
# MAIN
# ==================================================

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

    print(f"Device: {device}")

    with open(
        METADATA_DIR / "class_mapping.json",
        encoding="utf-8"
    ) as file:

        class_mapping = json.load(file)

    fold_paths = create_cv_splits()

    model_names = (

        [
            "lstm",
            "bilstm_attention",
            "transformer"
        ]

        if args.model == "all"

        else [args.model]
    )

    results = []

    for model_name in model_names:

        for fold, paths in enumerate(
            fold_paths,
            start=1
        ):

            train_path, val_path = paths

            summary = train_fold(
                model_name,
                fold,
                train_path,
                val_path,
                class_mapping,
                device,
                args
            )

            results.append(summary)

    summarize_results(results)


if __name__ == "__main__":
    main()
