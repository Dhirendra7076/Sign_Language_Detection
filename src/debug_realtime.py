
from pathlib import Path
import argparse
import time
import csv

import cv2
import numpy as np
import torch

from realtime import load_model, predict

from landmarks import (
    create_holistic,
    process_frame,
    extract_keypoints,
    detection_flags,
    draw_landmarks
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "results" / "webcam_debug"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--camera", type=int, default=0)

    parser.add_argument("--label", required=True)

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model, class_names = load_model(device)

    expected_label = args.label.strip().lower()

    if expected_label not in class_names.values():
        raise ValueError(
            f"Unknown label. Choose from: {class_names}"
        )

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    recording = False

    sequence = []
    flag_sequence = []

    prediction_text = "Press S to start"

    recording_start = 0.0

    attempts = 0
    correct = 0

    previous_time = time.perf_counter()
    fps = 0.0

    log_path = OUTPUT_DIR / "isolated_predictions.csv"

    print("\nISOLATED GESTURE DEBUGGING")
    print("=" * 50)
    print(f"Expected sign: {expected_label}")
    print("S - Start recording")
    print("E - End recording and predict")
    print("R - Reset recording")
    print("Q - Quit")

    try:

        with create_holistic() as holistic:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                height, width = frame.shape[:2]

                if width > 960:

                    scale = 960 / width

                    frame = cv2.resize(
                        frame,
                        (960, max(1, int(height * scale)))
                    )

                results = process_frame(
                    frame,
                    holistic
                )

                keypoints = extract_keypoints(results)

                flags = detection_flags(results)

                if recording:

                    sequence.append(keypoints)

                    flag_sequence.append(flags)

                current_time = time.perf_counter()

                instant_fps = 1 / max(
                    current_time - previous_time,
                    1e-6
                )

                previous_time = current_time

                fps = (
                    instant_fps if fps == 0
                    else 0.9 * fps + 0.1 * instant_fps
                )

                frame = draw_landmarks(frame, results)

                display = cv2.flip(frame, 1)

                status = (
                    f"Recording: {len(sequence)} frames"
                    if recording
                    else "Ready"
                )

                cv2.rectangle(
                    display,
                    (0, 0),
                    (display.shape[1], 125),
                    (25, 25, 25),
                    -1
                )

                lines = [
                    f"Expected: {expected_label}",
                    status,
                    prediction_text,
                    f"FPS: {fps:.1f} | Score: {correct}/{attempts}"
                ]

                for i, line in enumerate(lines):

                    cv2.putText(
                        display,
                        line,
                        (10, 25 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 100),
                        1
                    )

                cv2.imshow(
                    "Isolated Gesture Debugger",
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    break

                elif key == ord("s"):

                    sequence.clear()
                    flag_sequence.clear()

                    recording = True

                    recording_start = time.perf_counter()

                    prediction_text = "Perform gesture"

                    print("\nRecording started...")

                elif key == ord("e") and recording:

                    recording = False

                    duration = (
                        time.perf_counter() - recording_start
                    )

                    if len(sequence) < 8:

                        prediction_text = "Too few frames"

                        print("Recording too short.")

                        continue

                    try:

                        probabilities = predict(
                            model,
                            sequence,
                            flag_sequence,
                            device
                        )

                    except ValueError as error:

                        prediction_text = "Preprocessing failed"

                        print(error)

                        continue

                    class_id = int(
                        np.argmax(probabilities)
                    )

                    predicted_label = class_names[class_id]

                    confidence = float(
                        probabilities[class_id]
                    )

                    attempts += 1

                    is_correct = (
                        predicted_label == expected_label
                    )

                    correct += int(is_correct)

                    prediction_text = (
                        f"{predicted_label}: {confidence:.1%}"
                    )

                    detection_rates = np.stack(
                        flag_sequence
                    ).mean(axis=0)

                    print("\n" + "=" * 50)

                    print(f"Expected: {expected_label}")
                    print(f"Predicted: {predicted_label}")
                    print(f"Confidence: {confidence:.2%}")
                    print(f"Correct: {is_correct}")
                    print(f"Frames: {len(sequence)}")
                    print(f"Duration: {duration:.2f}s")

                    print(
                        f"Effective FPS: "
                        f"{len(sequence) / max(duration, 1e-6):.2f}"
                    )

                    print("\nDetection rates:")

                    for part, rate in zip(
                        ["Pose", "Face", "Left hand", "Right hand"],
                        detection_rates
                    ):

                        print(f"{part}: {rate:.2%}")

                    print("\nClass probabilities:")

                    for idx in np.argsort(probabilities)[::-1]:

                        print(
                            f"{class_names[int(idx)]:12s}: "
                            f"{probabilities[idx]:.2%}"
                        )

                    record = {

                        "expected": expected_label,

                        "predicted": predicted_label,

                        "confidence": confidence,

                        "correct": int(is_correct),

                        "frames": len(sequence),

                        "duration": duration,

                        "effective_fps": (
                            len(sequence) / max(duration, 1e-6)
                        ),

                        "pose_detection": detection_rates[0],

                        "face_detection": detection_rates[1],

                        "left_hand_detection": detection_rates[2],

                        "right_hand_detection": detection_rates[3]

                    }

                    for idx, probability in enumerate(
                        probabilities
                    ):

                        record[
                            f"prob_{class_names[idx]}"
                        ] = float(probability)

                    write_header = (
                        not log_path.exists()
                        or log_path.stat().st_size == 0
                    )

                    with open(
                        log_path,
                        "a",
                        newline="",
                        encoding="utf-8"
                    ) as file:

                        writer = csv.DictWriter(
                            file,
                            fieldnames=list(record.keys())
                        )

                        if write_header:
                            writer.writeheader()

                        writer.writerow(record)

                    print(f"\nScore: {correct}/{attempts}")

                elif key == ord("r"):

                    recording = False

                    sequence.clear()
                    flag_sequence.clear()

                    prediction_text = "Reset"

    finally:

        cap.release()

        cv2.destroyAllWindows()

    print("\nSESSION SUMMARY")
    print("=" * 50)
    print(f"Expected sign: {expected_label}")
    print(f"Correct: {correct}/{attempts}")

    if attempts:

        print(
            f"Accuracy: {correct / attempts:.2%}"
        )

    print(f"Results saved to: {log_path}")


if __name__ == "__main__":
    main()
