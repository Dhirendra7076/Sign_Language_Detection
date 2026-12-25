
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from features import (
    preprocess_sequence,
    SEQUENCE_LENGTH,
    FEATURE_DIM
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

INPUT_MANIFEST = (
    METADATA_DIR / "keypoint_manifest.csv"
)

OUTPUT_MANIFEST = (
    METADATA_DIR / "processed_manifest.csv"
)

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    df = pd.read_csv(INPUT_MANIFEST)

    records = []
    failures = []

    for row in tqdm(
        df.to_dict("records"),
        desc="Preprocessing sequences"
    ):

        input_path = (
            PROJECT_ROOT / row["keypoint_path"]
        )

        output_path = (
            PROCESSED_DIR / f"{input_path.stem}.npy"
        )

        try:

            with np.load(input_path) as data:

                keypoints = data["keypoints"]

                flags = data["detection_flags"]

            features = preprocess_sequence(
                keypoints,
                flags
            )

            np.save(output_path, features)

            records.append({
                **row,

                "processed_path": (
                    output_path.relative_to(
                        PROJECT_ROOT
                    ).as_posix()
                ),

                "sequence_length": features.shape[0],

                "processed_feature_dim": features.shape[1]
            })

        except Exception as error:

            failures.append({
                "video_path": row["video_path"],
                "error": str(error)
            })

            tqdm.write(
                f"Failed: {input_path.name} | {error}"
            )

    pd.DataFrame(
        failures,
        columns=["video_path", "error"]
    ).to_csv(
        METADATA_DIR / "preprocessing_failures.csv",
        index=False
    )

    if not records:
        raise RuntimeError(
            "No sequences processed successfully."
        )

    output_df = pd.DataFrame(records)

    output_df.to_csv(
        OUTPUT_MANIFEST,
        index=False
    )

    print("\n" + "=" * 50)
    print("PREPROCESSING SUMMARY")
    print("=" * 50)

    print(f"Successful videos: {len(records)}")
    print(f"Failed videos: {len(failures)}")

    print(
        f"Total classes: "
        f"{output_df['class_id'].nunique()}"
    )

    print(f"Sequence length: {SEQUENCE_LENGTH}")
    print(f"Features per frame: {FEATURE_DIM}")

    print(
        f"Final sample shape: "
        f"({SEQUENCE_LENGTH}, {FEATURE_DIM})"
    )

    print("\nClass distribution:")

    print(
        output_df.groupby("class_key")
        .size()
        .to_string()
    )

    print(f"\nManifest saved: {OUTPUT_MANIFEST}")


if __name__ == "__main__":
    main()
