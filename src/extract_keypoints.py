
from pathlib import Path
import hashlib
import argparse

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from landmarks import (
    create_holistic,
    process_frame,
    extract_keypoints,
    detection_flags,
    draw_landmarks
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "metadata" / "manifest.csv"
)

KEYPOINT_DIR = (
    PROJECT_ROOT / "data" / "keypoints"
)

OUTPUT_MANIFEST = (
    PROJECT_ROOT / "data" / "metadata"
    / "keypoint_manifest.csv"
)

KEYPOINT_DIR.mkdir(parents=True, exist_ok=True)


def process_video(video_path, preview=False):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    sequence = []
    flags = []

    try:

        # A fresh tracking state for every video
        with create_holistic() as holistic:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                # Preserve aspect ratio while reducing
                # unnecessary high-resolution computation.
                height, width = frame.shape[:2]

                if width > 960:

                    scale = 960 / width

                    frame = cv2.resize(
                        frame,
                        (
                            960,
                            max(1, int(height * scale))
                        )
                    )

                results = process_frame(
                    frame,
                    holistic
                )

                keypoints = extract_keypoints(results)

                sequence.append(keypoints)

                flags.append(
                    detection_flags(results)
                )

                if preview:

                    annotated_frame = draw_landmarks(
                        frame.copy(),
                        results
                    )

                    cv2.imshow(
                        "MediaPipe Holistic",
                        annotated_frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        preview = False
                        cv2.destroyAllWindows()

    finally:

        cap.release()

        if preview:
            cv2.destroyAllWindows()

    if not sequence:
        raise RuntimeError("No frames extracted.")

    sequence = np.stack(sequence).astype(np.float32)

    flags = np.stack(flags).astype(np.uint8)

    if not np.isfinite(sequence).all():
        raise RuntimeError("Non-finite landmark values.")

    return sequence, flags, fps


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--preview",
        action="store_true"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    df = pd.read_csv(MANIFEST_PATH)

    if args.limit is not None:
        df = df.head(args.limit)

    records = []
    failures = []

    for row in tqdm(
        df.to_dict("records"),
        desc="Extracting landmarks"
    ):

        video_path = (
            PROJECT_ROOT / row["video_path"]
        )

        sample_id = hashlib.sha256(
            row["video_path"].encode("utf-8")
        ).hexdigest()[:16]

        output_path = (
            KEYPOINT_DIR / f"{sample_id}.npz"
        )

        try:

            if output_path.exists() and not args.overwrite:

                with np.load(output_path) as data:

                    sequence = data["keypoints"]
                    flags = data["detection_flags"]
                    fps = float(data["fps"])

            else:

                sequence, flags, fps = process_video(
                    video_path,
                    preview=args.preview
                )

                np.savez_compressed(
                    output_path,
                    keypoints=sequence,
                    detection_flags=flags,
                    fps=np.float32(fps)
                )

            if (
                sequence.ndim != 2
                or sequence.shape[1] != 1662
                or flags.shape != (len(sequence), 4)
            ):
                raise ValueError("Invalid saved feature shape.")

            detection_rates = flags.mean(axis=0)

            records.append({
                **row,

                "keypoint_path": output_path.relative_to(
                    PROJECT_ROOT
                ).as_posix(),

                "num_frames": sequence.shape[0],

                "feature_dim": sequence.shape[1],

                "fps": fps,

                "pose_detection_rate": detection_rates[0],

                "face_detection_rate": detection_rates[1],

                "left_hand_detection_rate": detection_rates[2],

                "right_hand_detection_rate": detection_rates[3]
            })

        except Exception as error:

            failures.append({
                "video_path": row["video_path"],
                "error": str(error)
            })

            tqdm.write(
                f"Failed: {video_path.name} | {error}"
            )

    # Keep limited test runs separate from the full manifest.
    manifest_path = (
        OUTPUT_MANIFEST
        if args.limit is None
        else OUTPUT_MANIFEST.with_name(
            "keypoint_manifest_test.csv"
        )
    )

    failure_path = manifest_path.with_name(
        manifest_path.stem + "_failures.csv"
    )

    pd.DataFrame(
        failures,
        columns=["video_path", "error"]
    ).to_csv(failure_path, index=False)

    if not records:
        raise RuntimeError("No videos processed successfully.")

    output_df = pd.DataFrame(records)

    output_df.to_csv(
        manifest_path,
        index=False
    )

    print("\n" + "=" * 50)
    print("KEYPOINT EXTRACTION SUMMARY")
    print("=" * 50)

    print(f"Successful videos: {len(records)}")
    print(f"Failed videos: {len(failures)}")

    print(
        f"Classes processed: "
        f"{output_df['class_id'].nunique()}"
    )

    print(
        f"Average frames: "
        f"{output_df['num_frames'].mean():.2f}"
    )

    print(
        f"Minimum frames: "
        f"{output_df['num_frames'].min()}"
    )

    print(
        f"Maximum frames: "
        f"{output_df['num_frames'].max()}"
    )

    print("\nAverage detection rates:")

    for part in [
        "pose",
        "face",
        "left_hand",
        "right_hand"
    ]:

        rate = output_df[
            f"{part}_detection_rate"
        ].mean()

        print(f"{part}: {rate:.2%}")

    print(f"\nManifest saved: {manifest_path}")


if __name__ == "__main__":
    main()
