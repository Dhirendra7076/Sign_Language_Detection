
from pathlib import Path

import numpy as np
import pandas as pd

from tqdm import tqdm

from features_v2 import (
    preprocess_sequence_v2,
    FEATURE_DIM,
    SEQUENCE_LENGTH
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_v2"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    manifest_path = (
        METADATA_DIR / "keypoint_manifest.csv"
    )

    manifest = pd.read_csv(
        manifest_path
    )

    processed_records = []

    failures = []

    feature_min = float("inf")

    feature_max = float("-inf")

    print("\nFEATURE ENGINEERING V2")
    print("=" * 60)

    print("Total samples:", len(manifest))

    print("Sequence length:", SEQUENCE_LENGTH)

    print("Feature dimension:", FEATURE_DIM)

    for _, row in tqdm(
        manifest.iterrows(),
        total=len(manifest),
        desc="Generating V2 features"
    ):

        input_path = (
            PROJECT_ROOT / row["keypoint_path"]
        )

        try:

            with np.load(input_path) as data:

                keypoints = data["keypoints"]

                flags = data["detection_flags"]

            features = preprocess_sequence_v2(
                keypoints,
                flags,
                feature_config="v2_c"
            )

            output_path = (
                OUTPUT_DIR
                / f"{input_path.stem}.npy"
            )

            np.save(
                output_path,
                features
            )

            record = row.to_dict()

            record["processed_path"] = (
                output_path.relative_to(
                    PROJECT_ROOT
                ).as_posix()
            )

            record["sequence_length"] = (
                SEQUENCE_LENGTH
            )

            record["processed_feature_dim"] = (
                FEATURE_DIM
            )

            record["feature_version"] = "v2"

            processed_records.append(record)

            feature_min = min(
                feature_min,
                float(features.min())
            )

            feature_max = max(
                feature_max,
                float(features.max())
            )

        except Exception as error:

            failures.append({
                "video_path": row["video_path"],
                "error": str(error)
            })

    processed_df = pd.DataFrame(
        processed_records
    )

    failure_df = pd.DataFrame(
        failures,
        columns=["video_path", "error"]
    )

    processed_df.to_csv(
        METADATA_DIR
        / "processed_manifest_v2.csv",
        index=False
    )

    failure_df.to_csv(
        METADATA_DIR
        / "preprocessing_failures_v2.csv",
        index=False
    )

    print("\n" + "=" * 60)

    print("V2 PREPROCESSING SUMMARY")

    print("=" * 60)

    print(
        "Successful samples:",
        len(processed_df)
    )

    print(
        "Failed samples:",
        len(failure_df)
    )

    if processed_df.empty:

        raise RuntimeError(
            "No samples were processed."
        )

    print(
        "Classes:",
        processed_df["class_id"].nunique()
    )

    print(
        "Feature shape:",
        (SEQUENCE_LENGTH, FEATURE_DIM)
    )

    print(
        "Minimum feature value:",
        feature_min
    )

    print(
        "Maximum feature value:",
        feature_max
    )

    print("\nClass distribution:")

    print(
        processed_df["label"].value_counts()
    )

    print("\nOutput directory:", OUTPUT_DIR)

    if failures:

        raise RuntimeError(
            "Some samples failed. Review the "
            "failure report before training."
        )

    print("\nV2 PREPROCESSING COMPLETE")


if __name__ == "__main__":

    main()
