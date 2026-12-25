
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

INPUT_MANIFEST = (
    METADATA_DIR / "processed_manifest.csv"
)

RANDOM_SEED = 42


def main():

    df = pd.read_csv(INPUT_MANIFEST)

    rng = np.random.default_rng(RANDOM_SEED)

    train_parts = []
    val_parts = []
    test_parts = []

    for class_id, group in df.groupby("class_id"):

        group = group.reset_index(drop=True)

        num_samples = len(group)

        if num_samples < 3:

            raise ValueError(
                f"Class {class_id} has fewer "
                "than 3 samples."
            )

        indices = rng.permutation(num_samples)

        group = group.iloc[indices].reset_index(
            drop=True
        )

        num_val = max(
            1, round(num_samples * 0.15)
        )

        num_test = max(
            1, round(num_samples * 0.15)
        )

        num_train = (
            num_samples - num_val - num_test
        )

        if num_train < 1:
            raise ValueError("Insufficient training samples.")

        train_parts.append(
            group.iloc[:num_train]
        )

        val_parts.append(
            group.iloc[
                num_train:num_train + num_val
            ]
        )

        test_parts.append(
            group.iloc[num_train + num_val:]
        )

    train_df = pd.concat(
        train_parts,
        ignore_index=True
    )

    val_df = pd.concat(
        val_parts,
        ignore_index=True
    )

    test_df = pd.concat(
        test_parts,
        ignore_index=True
    )

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    # Check for overlapping video paths
    train_paths = set(train_df["video_path"])
    val_paths = set(val_df["video_path"])
    test_paths = set(test_df["video_path"])

    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    assert (
        len(train_df) + len(val_df) + len(test_df)
        == len(df)
    )

    train_df.to_csv(
        METADATA_DIR / "train.csv",
        index=False
    )

    val_df.to_csv(
        METADATA_DIR / "val.csv",
        index=False
    )

    test_df.to_csv(
        METADATA_DIR / "test.csv",
        index=False
    )

    combined = pd.concat([
        train_df,
        val_df,
        test_df
    ], ignore_index=True)

    combined.to_csv(
        METADATA_DIR / "splits.csv",
        index=False
    )

    print("\nDATASET SPLIT SUMMARY")
    print("=" * 50)

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Testing samples: {len(test_df)}")

    print(f"Total samples: {len(combined)}")

    print("\nClass distribution:")

    distribution = pd.crosstab(
        combined["class_key"],
        combined["split"]
    )

    print(distribution)

    print("\nNo overlapping video paths found.")

    print(
        "Note: This is a video-level split, "
        "not a verified signer-independent split."
    )


if __name__ == "__main__":
    main()
