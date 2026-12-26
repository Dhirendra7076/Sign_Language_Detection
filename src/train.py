
from pathlib import Path
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, f1_score

from dataset import create_dataloaders

from models import (
    build_model,
    count_parameters
)

from features import (
    FEATURE_DIM,
    SEQUENCE_LENGTH
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

RESULTS_DIR = PROJECT_ROOT / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ==================================================
# CLASS WEIGHTS
# ==================================================

def calculate_class_weights(train_loader, num_classes):

    labels = train_loader.dataset.df[
        "class_id"
    ].to_numpy(dtype=int)

    counts = np.bincount(
        labels,
        minlength=num_classes
    )

    if len(counts) != num_classes or np.any(counts == 0):

        raise ValueError(
            "Invalid or missing training classes."
        )

    weights = len(labels) / (
        num_classes * counts
    )

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


# ==================================================
# TRAINING AND VALIDATION
# ==================================================

def run_epoch(
    model,
    loader,
    criterion,
    device,
    num_classes,
    optimizer=None
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0

    total_weight = 0.0

    all_predictions = []

    all_labels = []

    with torch.set_grad_enabled(training):

        for features, labels in loader:

            features = features.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            logits = model(features)

            loss = criterion(logits, labels)

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite loss detected."
                )

            if training:

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

            batch_weight = criterion.weight[
                labels
            ].sum().item()

            total_loss += loss.item() * batch_weight

            total_weight += batch_weight

            predictions = logits.argmax(dim=1)

            all_predictions.extend(
                predictions.detach().cpu().tolist()
            )

            all_labels.extend(
                labels.detach().cpu().tolist()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0
    )

    return {
        "loss": total_loss / total_weight,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


# ==================================================
# TRAINING CURVES
# ==================================================

def plot_history(history, output_dir):

    df = pd.DataFrame(history)

    metrics = [
        ("loss", "Loss"),
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1")
    ]

    for metric, title in metrics:

        plt.figure(figsize=(9, 5))

        plt.plot(
            df["epoch"],
            df[f"train_{metric}"],
            label="Training"
        )

        plt.plot(
            df["epoch"],
            df[f"val_{metric}"],
            label="Validation"
        )

        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(title)

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output_dir / f"{metric}.png",
            dpi=150
        )

        plt.close()


# ==================================================
# MAIN TRAINING PIPELINE
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "lstm",
            "bilstm_attention",
            "transformer"
        ],
        default="lstm"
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

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--no-augment",
        action="store_true"
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    with open(
        METADATA_DIR / "class_mapping.json",
        encoding="utf-8"
    ) as file:

        class_mapping = json.load(file)

    num_classes = len(class_mapping)

    train_loader, val_loader, _ = (
        create_dataloaders(
            batch_size=args.batch_size,
            num_workers=0,
            augment=not args.no_augment
        )
    )

    model = build_model(
        args.model,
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

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )

    checkpoint_path = (
        CHECKPOINT_DIR / f"{args.model}_best.pt"
    )

    output_dir = RESULTS_DIR / args.model

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_f1 = -1.0

    best_loss = float("inf")

    best_epoch = 0

    patience_counter = 0

    history = []

    print("\nTRAINING CONFIGURATION")
    print("=" * 65)

    print(f"Model: {args.model}")
    print(f"Device: {device}")
    print(f"Classes: {num_classes}")

    if device.type == "cuda":

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    print(
        f"Parameters: "
        f"{count_parameters(model):,}"
    )

    print(
        f"Class weights: "
        f"{class_weights.cpu().tolist()}"
    )

    print(f"Maximum epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")

    print("=" * 65)

    training_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.perf_counter()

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

        current_lr = optimizer.param_groups[0]["lr"]

        elapsed = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,

            "train_loss": train_metrics["loss"],

            "train_accuracy": train_metrics["accuracy"],

            "train_macro_f1": train_metrics["macro_f1"],

            "val_loss": val_metrics["loss"],

            "val_accuracy": val_metrics["accuracy"],

            "val_macro_f1": val_metrics["macro_f1"],

            "learning_rate": current_lr,

            "epoch_seconds": elapsed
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

            best_loss = val_metrics["loss"]

            best_epoch = epoch

            patience_counter = 0

            torch.save({
                "model_name": args.model,

                "model_state_dict": model.state_dict(),

                "num_classes": num_classes,

                "class_mapping": class_mapping,

                "feature_dim": FEATURE_DIM,

                "sequence_length": SEQUENCE_LENGTH,

                "epoch": epoch,

                "val_accuracy": val_metrics["accuracy"],

                "val_macro_f1": best_f1,

                "val_loss": best_loss,

                "seed": args.seed

            }, checkpoint_path)

        else:

            patience_counter += 1

        marker = " | BEST" if improved else ""

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy']:.2%} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.2%} | "
            f"Val F1: {val_metrics['macro_f1']:.4f} | "
            f"LR: {current_lr:.6f} | "
            f"{elapsed:.2f}s"
            f"{marker}"
        )

        pd.DataFrame(history).to_csv(
            output_dir / "history.csv",
            index=False
        )

        if patience_counter >= args.patience:

            print(
                f"\nEarly stopping at epoch {epoch}"
            )

            break

    total_time = (
        time.perf_counter() - training_start
    )

    plot_history(history, output_dir)

    summary = {
        "model": args.model,
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_loss": best_loss,
        "training_seconds": total_time,
        "epochs_completed": len(history),
        "device": str(device),
        "configuration": vars(args)
    }

    with open(
        output_dir / "training_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nTRAINING COMPLETE")
    print("=" * 50)

    print(f"Model: {args.model}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Training time: {total_time:.2f} seconds")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
