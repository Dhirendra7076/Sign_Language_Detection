
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extract_keypoints import process_video
from realtime import load_model, predict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, class_names = load_model(device)

    test_df = pd.read_csv(
        PROJECT_ROOT / "data/metadata/test.csv"
    )

    records = []

    print("\nORIGINAL VIDEO INFERENCE TEST")
    print("=" * 60)

    for _, row in test_df.iterrows():

        video_path = PROJECT_ROOT / row["video_path"]

        expected = class_names[int(row["class_id"])]

        # Extract landmarks directly from original video
        keypoints, flags, fps = process_video(
            video_path,
            preview=False
        )

        # Use the same prediction function as webcam inference
        probabilities = predict(
            model,
            keypoints,
            flags,
            device
        )

        predicted_id = int(np.argmax(probabilities))

        predicted = class_names[predicted_id]

        confidence = float(probabilities[predicted_id])

        correct = expected == predicted

        detection_rates = flags.mean(axis=0)

        records.append({
            "expected": expected,
            "predicted": predicted,
            "confidence": confidence,
            "correct": int(correct),
            "frames": len(keypoints),
            "fps": fps,
            "pose_detection": detection_rates[0],
            "face_detection": detection_rates[1],
            "left_hand_detection": detection_rates[2],
            "right_hand_detection": detection_rates[3]
        })

        print(
            f"Expected: {expected:12s} | "
            f"Predicted: {predicted:12s} | "
            f"Confidence: {confidence:.2%} | "
            f"Correct: {correct}"
        )

    results = pd.DataFrame(records)

    output_dir = PROJECT_ROOT / "results/webcam_debug"

    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "original_video_predictions.csv",
        index=False
    )

    print("\nFINAL RESULTS")
    print("=" * 60)

    print(f"Videos tested: {len(results)}")

    print(f"Correct: {results['correct'].sum()}")

    print(f"Accuracy: {results['correct'].mean():.2%}")

    print("\nAverage detection rates:")

    print(
        results[[
            "pose_detection",
            "face_detection",
            "left_hand_detection",
            "right_hand_detection"
        ]].mean()
    )


if __name__ == "__main__":
    main()
