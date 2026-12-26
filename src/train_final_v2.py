
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from dataset_v2 import SignLanguageDatasetV2
from features_v2 import FEATURE_CONFIGS, SEQUENCE_LENGTH
from models import build_model, count_parameters

from train import (
    set_seed,
    calculate_class_weights,
    run_epoch,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

ABLATION_DIR = PROJECT_ROOT / "results" / "ablation"

GROUPED_CV_DIR = (
    PROJECT_ROOT / "results" / "grouped_cv_v2"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "final_model_v2"
)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

MODEL_NAME = "bilstm_attention"

FEATURE_CONFIG = "v2_c"

AUGMENTATION_PROFILE = "full"

EXPERIMENT_NAME = "v2_e"

FEATURE_DIM = FEATURE_CONFIGS[FEATURE_CONFIG]

SEED = 42


# ==========================================================
# LOAD CLASS MAPPING
# ==========================================================

def load_class_mapping():

    mapping_path = METADATA_DIR / "class_mapping.json"

    with open(mapping_path, "r", encoding="utf-8") as file:
        class_mapping = json.load(file)

    class_ids = sorted(
        int(value)
        for value in class_mapping.values()
    )

    expected_ids = list(range(len(class_mapping)))

    if class_ids != expected_ids:
        raise ValueError(
            "Class mapping must contain consecutive class IDs."
        )

    return class_mapping


# ==========================================================
# LOAD CROSS-VALIDATION RESULTS
# ==========================================================

def load_cv_summary():

    summary_path = (
        GROUPED_CV_DIR
        / EXPERIMENT_NAME
        / "grouped_cv_summary.json"
    )

    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    with open(summary_path, "r", encoding="utf-8") as file:
        summary = json.load(file)

    return summary


def determine_training_epochs():

    fold_results_path = (
        GROUPED_CV_DIR
        / EXPERIMENT_NAME
        / "fold_results.csv"
    )

    fold_results = pd.read_csv(fold_results_path)

    if "best_epoch" not in fold_results.columns:
        raise ValueError(
            "best_epoch column not found in fold results."
        )

    best_epochs = fold_results["best_epoch"].to_numpy()

    final_epochs = max(
        1,
        int(np.ceil(np.median(best_epochs)))
    )

    print("\nCROSS-VALIDATION EPOCH SELECTION")
    print("-" * 60)

    print("Best fold epochs:", best_epochs.tolist())
    print("Selected training epochs:", final_epochs)

    return final_epochs


# ==========================================================
# CREATE FINAL TRAINING DATASET
# ==========================================================

def create_training_loader(batch_size, seed):

    manifest_path = (
        METADATA_DIR / "grouped_manifest.csv"
    )

    dataset = SignLanguageDatasetV2(
        manifest_path=manifest_path,
        feature_config=FEATURE_CONFIG,
        augmentation_profile=AUGMENTATION_PROFILE,
        seed=seed,
    )

    if dataset.df["video_path"].duplicated().any():
        raise ValueError(
            "Duplicate video paths in final training dataset."
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        drop_last=False,
    )

    return loader


# ==========================================================
# TRAINING HISTORY PLOTS
# ==========================================================

def save_training_plots(history_df, output_dir):

    metrics = [
        ("train_loss", "Training Loss", "loss.png"),
        (
            "train_accuracy",
            "Training Accuracy",
            "accuracy.png",
        ),
        (
            "train_macro_f1",
            "Training Macro F1",
            "macro_f1.png",
        ),
    ]

    for column, title, filename in metrics:

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            history_df["epoch"],
            history_df[column],
            marker="o",
            linewidth=2,
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            output_dir / filename,
            dpi=150,
        )

        plt.close(fig)


# ==========================================================
# MAIN TRAINING FUNCTION
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    if args.smoke_test:

        output_dir = OUTPUT_DIR / "smoke_test"

        checkpoint_path = (
            CHECKPOINT_DIR / "final_model_v2_smoke.pt"
        )

        epochs = 2

    else:

        output_dir = OUTPUT_DIR

        checkpoint_path = (
            CHECKPOINT_DIR / "final_model_v2.pt"
        )

        epochs = (
            args.epochs
            if args.epochs is not None
            else determine_training_epochs()
        )

    if epochs < 1:
        raise ValueError("Epochs must be positive.")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    class_mapping = load_class_mapping()

    num_classes = len(class_mapping)

    cv_summary = load_cv_summary()

    train_loader = create_training_loader(
        batch_size=args.batch_size,
        seed=args.seed,
    )

    dataset = train_loader.dataset

    observed_ids = set(
        dataset.df["class_id"].astype(int)
    )

    if observed_ids != set(range(num_classes)):
        raise ValueError(
            "Training classes do not match class mapping."
        )

    model = build_model(
        model_name=MODEL_NAME,
        num_classes=num_classes,
        input_dim=FEATURE_DIM,
    ).to(device)

    class_weights = calculate_class_weights(
        train_loader,
        num_classes,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    print("\n" + "=" * 65)
    print("FINAL V2-E MODEL TRAINING")
    print("=" * 65)

    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("Model:", MODEL_NAME)
    print("Feature configuration:", FEATURE_CONFIG)
    print("Feature dimension:", FEATURE_DIM)
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Augmentation:", AUGMENTATION_PROFILE)
    print("Training samples:", len(dataset))
    print("Classes:", num_classes)
    print("Parameters:", count_parameters(model))
    print("Epochs:", epochs)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.lr)
    print("Smoke test:", args.smoke_test)

    print("\nCLASS DISTRIBUTION")
    print("-" * 65)

    print(
        dataset.df["label"]
        .value_counts()
        .to_string()
    )

    print("\nCLASS WEIGHTS")
    print("-" * 65)

    for class_name, class_id in sorted(
        class_mapping.items(),
        key=lambda item: int(item[1]),
    ):

        weight = class_weights[int(class_id)].item()

        print(
            f"{class_name:30s} {weight:.4f}"
        )

    history = []

    start_time = time.perf_counter()

    # ======================================================
    # TRAINING LOOP
    # ======================================================

    print("\nTRAINING")
    print("-" * 65)

    for epoch in range(1, epochs + 1):

        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            optimizer=optimizer,
        )

        if not all(
            np.isfinite(train_metrics[key])
            for key in ["loss", "accuracy", "macro_f1"]
        ):
            raise RuntimeError(
                "Non-finite training metrics detected."
            )

        epoch_seconds = (
            time.perf_counter() - epoch_start
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": epoch_seconds,
        })

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"Loss: {train_metrics['loss']:.4f} | "
            f"Acc: {train_metrics['accuracy']:.4f} | "
            f"F1: {train_metrics['macro_f1']:.4f} | "
            f"Time: {epoch_seconds:.2f}s",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_seconds = (
        time.perf_counter() - start_time
    )

    # ======================================================
    # SAVE FINAL CHECKPOINT
    # ======================================================

    checkpoint = {
        "model_name": MODEL_NAME,
        "model_state_dict": model.state_dict(),
        "num_classes": num_classes,
        "class_mapping": class_mapping,
        "feature_dim": FEATURE_DIM,
        "feature_config": FEATURE_CONFIG,
        "feature_version": "v2",
        "sequence_length": SEQUENCE_LENGTH,
        "augmentation_profile": AUGMENTATION_PROFILE,
        "experiment_name": EXPERIMENT_NAME,
        "epoch": epochs,
        "training_samples": len(dataset),
        "seed": args.seed,
        "cv_pooled_accuracy": cv_summary["pooled_accuracy"],
        "cv_pooled_macro_f1": cv_summary["pooled_macro_f1"],
        "signer_independence_verified": False,
        "smoke_test": args.smoke_test,
    }

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    # ======================================================
    # VERIFY CHECKPOINT
    # ======================================================

    restored_checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    restored_model = build_model(
        model_name=restored_checkpoint["model_name"],
        num_classes=restored_checkpoint["num_classes"],
        input_dim=restored_checkpoint["feature_dim"],
    ).to(device)

    restored_model.load_state_dict(
        restored_checkpoint["model_state_dict"]
    )

    model.eval()
    restored_model.eval()

    sample_input = torch.zeros(
        1,
        SEQUENCE_LENGTH,
        FEATURE_DIM,
        device=device,
    )

    with torch.inference_mode():

        original_logits = model(sample_input)

        restored_logits = restored_model(sample_input)

    torch.testing.assert_close(
        original_logits,
        restored_logits,
    )

    if not torch.isfinite(restored_logits).all():
        raise RuntimeError(
            "Restored model produced non-finite logits."
        )

    print("\n[PASS] Checkpoint restoration verified.")

    # ======================================================
    # SAVE TRAINING RESULTS
    # ======================================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        output_dir / "history.csv",
        index=False,
    )

    save_training_plots(
        history_df,
        output_dir,
    )

    summary = {
        "model_name": MODEL_NAME,
        "feature_config": FEATURE_CONFIG,
        "feature_dim": FEATURE_DIM,
        "sequence_length": SEQUENCE_LENGTH,
        "augmentation_profile": AUGMENTATION_PROFILE,
        "num_classes": num_classes,
        "parameters": count_parameters(model),
        "training_samples": len(dataset),
        "epochs": epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": 1e-4,
        "seed": args.seed,
        "final_train_loss": history[-1]["train_loss"],
        "final_train_accuracy": history[-1]["train_accuracy"],
        "final_train_macro_f1": history[-1]["train_macro_f1"],
        "cv_pooled_accuracy": cv_summary["pooled_accuracy"],
        "cv_pooled_macro_f1": cv_summary["pooled_macro_f1"],
        "training_seconds": training_seconds,
        "checkpoint_verified": True,
        "external_test_completed": False,
        "signer_independence_verified": False,
        "smoke_test": args.smoke_test,
        "checkpoint_path": (
            checkpoint_path
            .relative_to(PROJECT_ROOT)
            .as_posix()
        ),
    }

    with open(
        output_dir / "training_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("FINAL TRAINING SUMMARY")
    print("=" * 65)

    print("Training samples:", len(dataset))
    print("Epochs:", epochs)

    print(
        f"Final training loss: "
        f"{history[-1]['train_loss']:.4f}"
    )

    print(
        f"Final training accuracy: "
        f"{history[-1]['train_accuracy'] * 100:.2f}%"
    )

    print(
        f"Final training macro F1: "
        f"{history[-1]['train_macro_f1'] * 100:.2f}%"
    )

    print(
        f"Training time: "
        f"{training_seconds:.2f} seconds"
    )

    print("Checkpoint:", checkpoint_path)
    print("Results:", output_dir)
    print("External evaluation: PENDING")

    print("\nTRAINING COMPLETED", flush=True)


if __name__ == "__main__":
    main()
