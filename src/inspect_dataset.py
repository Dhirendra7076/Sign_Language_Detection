
from pathlib import Path
import json
import re

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

METADATA_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv"}


# --------------------------------------------------
# 2. Extract label from folder name
# --------------------------------------------------

def extract_label(folder_name):

    label = re.sub(r"^\d+\.\s*", "", folder_name)

    return label.strip().lower()


# --------------------------------------------------
# 3. Discover video files
# --------------------------------------------------

def discover_videos():

    if not RAW_DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {RAW_DATA_DIR}"
        )

    videos = sorted(
        path
        for path in RAW_DATA_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not videos:
        raise RuntimeError("No video files found.")

    return videos


# --------------------------------------------------
# 4. Generate dataset manifest
# --------------------------------------------------

def create_manifest(videos):

    records = []

    for video in videos:

        class_folder = video.parent.name
        category = video.parent.parent.name

        label = extract_label(class_folder)

        relative_path = video.relative_to(
            PROJECT_ROOT
        ).as_posix()

        records.append({
            "video_path": relative_path,
            "filename": video.name,
            "category": category,
            "label": label,
            "class_folder": class_folder
        })

    df = pd.DataFrame(records)

    # Use category and label together to avoid
    # collisions between different categories.
    df["class_key"] = (
        df["category"] + "/" + df["label"]
    )

    # Sort classes by category and folder number.
    classes = (
        df[["category", "class_folder", "class_key"]]
        .drop_duplicates(subset="class_key")
        .copy()
    )

    classes["folder_number"] = (
        classes["class_folder"]
        .str.extract(r"^(\d+)\.")[0]
        .astype(float)
    )

    classes = classes.sort_values(
        ["category", "folder_number", "class_key"]
    )

    class_mapping = {
        class_key: idx
        for idx, class_key in enumerate(
            classes["class_key"]
        )
    }

    df["class_id"] = df["class_key"].map(
        class_mapping
    )

    df = df.sort_values(
        ["class_id", "video_path"]
    ).reset_index(drop=True)

    return df, class_mapping


# --------------------------------------------------
# 5. Save metadata
# --------------------------------------------------

def save_metadata(df, class_mapping):

    manifest_path = METADATA_DIR / "manifest.csv"

    mapping_path = (
        METADATA_DIR / "class_mapping.json"
    )

    df.to_csv(manifest_path, index=False)

    with open(mapping_path, "w", encoding="utf-8") as file:

        json.dump(
            class_mapping,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nManifest saved: {manifest_path}")
    print(f"Class mapping saved: {mapping_path}")


# --------------------------------------------------
# 6. Analyze dataset
# --------------------------------------------------

def analyze_dataset(df):

    class_counts = (
        df.groupby(["class_id", "class_key"])
        .size()
        .reset_index(name="video_count")
    )

    print("\n" + "=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)

    print(f"Total videos: {len(df)}")
    print(f"Total classes: {df['class_id'].nunique()}")
    print(f"Total categories: {df['category'].nunique()}")

    print("\nClass distribution:\n")
    print(class_counts.to_string(index=False))

    print(
        f"\nMinimum samples per class: "
        f"{class_counts['video_count'].min()}"
    )

    print(
        f"Maximum samples per class: "
        f"{class_counts['video_count'].max()}"
    )

    print(
        f"Average samples per class: "
        f"{class_counts['video_count'].mean():.2f}"
    )

    class_counts.to_csv(
        METADATA_DIR / "class_distribution.csv",
        index=False
    )

    return class_counts


# --------------------------------------------------
# 7. Visualize class distribution
# --------------------------------------------------

def plot_distribution(class_counts):

    plt.figure(figsize=(12, 6))

    plt.bar(
        class_counts["class_key"],
        class_counts["video_count"],
        color="steelblue",
        edgecolor="black"
    )

    plt.xlabel("Sign classes")
    plt.ylabel("Number of videos")
    plt.title("INCLUDE Dataset - Class Distribution")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_path = (
        METADATA_DIR / "class_distribution.png"
    )

    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"\nDistribution plot saved: {output_path}")


# --------------------------------------------------
# 8. Main execution
# --------------------------------------------------

def main():

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Dataset directory: {RAW_DATA_DIR}")

    videos = discover_videos()

    print(f"\nDiscovered {len(videos)} video files.")

    df, class_mapping = create_manifest(videos)

    save_metadata(df, class_mapping)

    class_counts = analyze_dataset(df)

    plot_distribution(class_counts)

    print("\nDataset inspection completed successfully.")


if __name__ == "__main__":
    main()
