
from pathlib import Path
import re

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "grouped_cv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Provisional recording groups.
# These are NOT verified signer identities.

GROUP_RANGES = {
    "G01": (5177, 5185),
    "G02": (5257, 5265),
    "G03": (5335, 5343),
    "G04": (9289, 9297),
    "G05": (9368, 9376),
    "G06": (9448, 9456),
    "G07": (9534, 9542),
    "G08": (9565, 9587),
    "G09": (9719, 9726),
    "G10": (9844, 9855)
}


PARTITION_A = {
    "G01", "G02", "G03", "G08"
}

PARTITION_B = {
    "G04", "G05", "G06", "G07",
    "G09", "G10"
}


def assign_recording_group(video_path):

    filename = Path(video_path).stem

    match = re.fullmatch(
        r"MVI_(\d+)",
        filename,
        flags=re.IGNORECASE
    )

    if match is None:

        raise ValueError(
            f"Unexpected filename: {filename}"
        )

    video_number = int(match.group(1))

    matches = []

    for group_id, (start, end) in GROUP_RANGES.items():

        if start <= video_number <= end:

            matches.append(group_id)

    if len(matches) != 1:

        raise ValueError(
            f"Invalid group assignment: {filename}"
        )

    return matches[0]


def verify_partition(train_df, val_df, all_classes):

    train_groups = set(
        train_df["recording_group"]
    )

    val_groups = set(
        val_df["recording_group"]
    )

    overlap = train_groups & val_groups

    if overlap:

        raise ValueError(
            f"Recording group leakage: {overlap}"
        )

    train_videos = set(
        train_df["video_path"]
    )

    val_videos = set(
        val_df["video_path"]
    )

    if train_videos & val_videos:

        raise ValueError(
            "Video leakage detected."
        )

    if set(train_df["class_id"]) != all_classes:

        raise ValueError(
            "Training partition has missing classes."
        )

    if set(val_df["class_id"]) != all_classes:

        raise ValueError(
            "Validation partition has missing classes."
        )


def save_fold(fold, train_df, val_df):

    fold_dir = OUTPUT_DIR / f"fold_{fold}"

    fold_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df = train_df.copy()
    val_df = val_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"

    train_df.to_csv(
        fold_dir / "train.csv",
        index=False
    )

    val_df.to_csv(
        fold_dir / "val.csv",
        index=False
    )

    print(f"\nFOLD {fold}")
    print("-" * 50)

    print("Training samples:", len(train_df))
    print("Validation samples:", len(val_df))

    print(
        "Training groups:",
        sorted(train_df["recording_group"].unique())
    )

    print(
        "Validation groups:",
        sorted(val_df["recording_group"].unique())
    )

    distribution = pd.DataFrame({
        "train": train_df["label"].value_counts(),
        "val": val_df["label"].value_counts()
    }).fillna(0).astype(int)

    print("\nClass distribution:")
    print(distribution)

    distribution.to_csv(
        fold_dir / "class_distribution.csv"
    )

    print("\nGroup overlap: 0")
    print("Video overlap: 0")


def main():

    manifest_path = (
        METADATA_DIR / "processed_manifest.csv"
    )

    df = pd.read_csv(manifest_path)

    if df["video_path"].duplicated().any():

        raise ValueError(
            "Duplicate video paths in manifest."
        )

    df["recording_group"] = df[
        "video_path"
    ].apply(assign_recording_group)

    df["group_source"] = (
        "provisional_filename_range"
    )

    df["signer_verified"] = False

    all_classes = set(df["class_id"])

    print("\nGROUPED DATASET ANALYSIS")
    print("=" * 60)

    print("Total videos:", len(df))
    print("Total classes:", len(all_classes))

    print(
        "Recording groups:",
        df["recording_group"].nunique()
    )

    group_distribution = pd.crosstab(
        df["label"],
        df["recording_group"]
    )

    print("\nGroup distribution:")
    print(group_distribution)

    group_distribution.to_csv(
        OUTPUT_DIR / "group_distribution.csv"
    )

    groups_per_class = df.groupby(
        "label"
    )["recording_group"].nunique()

    print("\nRecording groups per class:")
    print(groups_per_class)

    df.to_csv(
        METADATA_DIR / "grouped_manifest.csv",
        index=False
    )

    if PARTITION_A & PARTITION_B:

        raise ValueError(
            "Partition definitions overlap."
        )

    partition_a = df[
        df["recording_group"].isin(PARTITION_A)
    ].copy()

    partition_b = df[
        df["recording_group"].isin(PARTITION_B)
    ].copy()

    if len(partition_a) + len(partition_b) != len(df):

        raise ValueError(
            "Some videos were not assigned."
        )

    verify_partition(
        partition_a,
        partition_b,
        all_classes
    )

    verify_partition(
        partition_b,
        partition_a,
        all_classes
    )

    save_fold(
        1,
        partition_a,
        partition_b
    )

    save_fold(
        2,
        partition_b,
        partition_a
    )

    print("\n" + "=" * 60)

    print("GROUPED DATASET PREPARATION COMPLETE")

    print("All samples assigned:", len(df))

    print("Group overlap: 0")

    print("Missing classes: 0")

    print("Number of folds: 2")

    print(
        "Note: signer independence is not verified."
    )


if __name__ == "__main__":
    main()
