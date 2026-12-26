
from pathlib import Path
import argparse
import json
import time

import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import SignLanguageDataset

from models import build_model, count_parameters

from train import (
    set_seed,
    calculate_class_weights,
    run_epoch
)

from features import FEATURE_DIM, SEQUENCE_LENGTH


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

CV_DIR = PROJECT_ROOT / "results" / "cross_validation"

OUTPUT_DIR = PROJECT_ROOT / "results" / "final_model"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=None)

    parser.add_argument("--batch-size", type=int, default=16)

    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()

    set_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Select architecture from CV results
    comparison = pd.read_csv(
        CV_DIR / "cv_comparison.csv"
    )

    comparison = comparison.sort_values(
        ["mean_macro_f1", "std_macro_f1", "parameters"],
        ascending=[False, True, True]
    )

    selected = comparison.iloc[0]

    model_name = str(selected["model"])

    epochs = (
        args.epochs
        if args.epochs is not None
        else int(selected["median_best_epoch"])
    )

    if epochs < 1:
        raise ValueError("Epochs must be positive.")

    with open(
        METADATA_DIR / "class_mapping.json",
        encoding="utf-8"
    ) as file:

        class_mapping = json.load(file)

    num_classes = len(class_mapping)

    development_path = CV_DIR / "development.csv"

    train_dataset = SignLanguageDataset(
        development_path,
        augment=True
    )

    test_df = pd.read_csv(
        METADATA_DIR / "test.csv"
    )

    assert set(
        train_dataset.df["video_path"]
    ).isdisjoint(
        set(test_df["video_path"])
    )

    generator = torch.Generator()

    generator.manual_seed(42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )

    # Initialize a completely fresh model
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
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-6
        )
    )

    print("\nFINAL TRAINING CONFIGURATION")
    print("=" * 55)

    print(f"Selected architecture: {model_name}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Reserved test samples: {len(test_df)}")
    print(f"Epochs: {epochs}")
    print(f"Device: {device}")
    print(f"Parameters: {count_parameters(model):,}")

    history = []

    start = time.perf_counter()

    for epoch in range(1, epochs + 1):

        metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            num_classes,
            optimizer
        )

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": metrics["loss"],
            "train_accuracy": metrics["accuracy"],
            "train_macro_f1": metrics["macro_f1"],
            "learning_rate": current_lr
        })

        scheduler.step()

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"Loss: {metrics['loss']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.2%} | "
            f"F1: {metrics['macro_f1']:.4f} | "
            f"LR: {current_lr:.6f}"
        )

    elapsed = time.perf_counter() - start

    checkpoint_path = (
        CHECKPOINT_DIR / "final_model.pt"
    )

    torch.save({

        "model_name": model_name,

        "model_state_dict": model.state_dict(),

        "num_classes": num_classes,

        "class_mapping": class_mapping,

        "feature_dim": FEATURE_DIM,

        "sequence_length": SEQUENCE_LENGTH,

        "epoch": epochs,

        "cv_mean_accuracy": float(
            selected["mean_accuracy"]
        ),

        "cv_mean_macro_f1": float(
            selected["mean_macro_f1"]
        ),

        "training_samples": len(train_dataset),

        "seed": 42

    }, checkpoint_path)

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        OUTPUT_DIR / "history.csv",
        index=False
    )

    for metric in [
        "train_loss",
        "train_accuracy",
        "train_macro_f1",
        "learning_rate"
    ]:

        plt.figure(figsize=(9, 5))

        plt.plot(
            history_df["epoch"],
            history_df[metric]
        )

        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.title(f"Final Model - {metric}")

        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{metric}.png",
            dpi=150
        )

        plt.close()

    summary = {
        "model": model_name,
        "epochs": epochs,
        "training_samples": len(train_dataset),
        "parameters": count_parameters(model),
        "training_seconds": elapsed,
        "final_training_loss": metrics["loss"],
        "final_training_accuracy": metrics["accuracy"],
        "final_training_macro_f1": metrics["macro_f1"]
    }

    with open(
        OUTPUT_DIR / "training_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nFINAL TRAINING COMPLETE")
    print("=" * 55)

    print(f"Model: {model_name}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Training accuracy: {metrics['accuracy']:.2%}")
    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
