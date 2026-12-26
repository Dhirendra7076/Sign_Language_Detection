
from pathlib import Path
from collections import deque, Counter

import argparse
import time

import cv2
import numpy as np
import torch

from landmarks import (
    create_holistic,
    process_frame,
    extract_keypoints,
    detection_flags,
    draw_landmarks
)

from features import (
    preprocess_sequence,
    FEATURE_DIM,
    SEQUENCE_LENGTH
)

from models import build_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" / "final_model.pt"
)


def load_model(device):

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    if checkpoint["feature_dim"] != FEATURE_DIM:
        raise ValueError("Feature dimension mismatch.")

    if checkpoint["sequence_length"] != SEQUENCE_LENGTH:
        raise ValueError("Sequence length mismatch.")

    model = build_model(
        checkpoint["model_name"],
        num_classes=checkpoint["num_classes"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    class_names = {
        index: name.split("/")[-1]
        for name, index
        in checkpoint["class_mapping"].items()
    }

    return model, class_names


def predict(
    model,
    sequence,
    flag_sequence,
    device
):

    keypoints = np.stack(sequence)

    flags = np.stack(flag_sequence)

    features = preprocess_sequence(
        keypoints,
        flags
    )

    tensor = torch.from_numpy(
        features
    ).unsqueeze(0).to(device)

    with torch.inference_mode():

        logits = model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    return probabilities[0].cpu().numpy()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera", type=int, default=0
    )

    parser.add_argument(
        "--window", type=int, default=60
    )

    parser.add_argument(
        "--stride", type=int, default=5
    )

    parser.add_argument(
        "--threshold", type=float, default=0.8
    )

    args = parser.parse_args()

    if args.window < 2 or args.stride < 1:
        raise ValueError("Invalid window or stride.")

    if not 0 <= args.threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, class_names = load_model(device)

    sequence = deque(maxlen=args.window)

    flag_sequence = deque(maxlen=args.window)

    prediction_history = deque(maxlen=5)

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)

    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_counter = 0

    displayed_label = "Collecting frames..."

    displayed_confidence = 0.0

    probabilities = None

    fps = 0.0

    previous_time = time.perf_counter()

    show_landmarks = True

    print("\nREAL-TIME SIGN LANGUAGE RECOGNITION")
    print("=" * 55)

    print(f"Device: {device}")
    print(f"Classes: {list(class_names.values())}")
    print(f"Window size: {args.window}")
    print(f"Prediction stride: {args.stride}")
    print(f"Confidence threshold: {args.threshold}")

    print("\nControls:")
    print("Q - Quit")
    print("R - Reset sequence")
    print("L - Toggle landmarks")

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
                        (
                            960,
                            max(1, int(height * scale))
                        )
                    )

                # Process unmirrored input
                results = process_frame(
                    frame,
                    holistic
                )

                keypoints = extract_keypoints(results)

                flags = detection_flags(results)

                sequence.append(keypoints)

                flag_sequence.append(flags)

                frame_counter += 1

                if len(sequence) < args.window:

                    displayed_label = (
                        f"Collecting: "
                        f"{len(sequence)}/{args.window}"
                    )

                    displayed_confidence = 0.0

                elif frame_counter % args.stride == 0:

                    window_flags = np.stack(
                        flag_sequence
                    )

                    # At least one hand must be detected
                    # in a sufficient portion of the window.
                    hand_presence = np.mean(
                        np.any(
                            window_flags[:, 2:4] == 1,
                            axis=1
                        )
                    )

                    if (
                        flags[0] == 0
                        or not np.any(flags[2:4])
                        or hand_presence < 0.4
                    ):

                        prediction_history.clear()

                        displayed_label = "No sign detected"

                        displayed_confidence = 0.0

                        probabilities = None

                    else:

                        try:

                            probabilities = predict(
                                model,
                                sequence,
                                flag_sequence,
                                device
                            )

                            class_id = int(
                                np.argmax(probabilities)
                            )

                            confidence = float(
                                probabilities[class_id]
                            )

                            if confidence >= args.threshold:

                                prediction_history.append(
                                    (class_id, confidence)
                                )

                            else:

                                prediction_history.append(
                                    (-1, confidence)
                                )

                            votes = Counter(
                                item[0]
                                for item
                                in prediction_history
                            )

                            winner, count = (
                                votes.most_common(1)[0]
                            )

                            if (
                                winner != -1
                                and count >= 3
                            ):

                                displayed_label = (
                                    class_names[winner]
                                )

                                displayed_confidence = (
                                    float(np.mean([
                                        conf
                                        for idx, conf
                                        in prediction_history
                                        if idx == winner
                                    ]))
                                )

                            else:

                                displayed_label = "Uncertain"

                                displayed_confidence = 0.0

                        except ValueError:

                            prediction_history.clear()

                            displayed_label = "Tracking lost"

                            displayed_confidence = 0.0

                            probabilities = None

                if show_landmarks:

                    frame = draw_landmarks(
                        frame,
                        results
                    )

                # Mirror only the displayed image.
                # The model receives unmirrored landmarks.
                display = cv2.flip(frame, 1)

                height, width = display.shape[:2]

                current_time = time.perf_counter()

                instant_fps = 1.0 / max(
                    current_time - previous_time,
                    1e-6
                )

                previous_time = current_time

                fps = (
                    instant_fps if fps == 0
                    else 0.9 * fps + 0.1 * instant_fps
                )

                # Prediction panel
                cv2.rectangle(
                    display,
                    (0, 0),
                    (width, 95),
                    (25, 25, 25),
                    -1
                )

                cv2.putText(
                    display,
                    f"Sign: {displayed_label}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 100),
                    2
                )

                cv2.putText(
                    display,
                    f"Confidence: "
                    f"{displayed_confidence:.1%}",
                    (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1
                )

                cv2.putText(
                    display,
                    f"FPS: {fps:.1f}",
                    (max(10, width - 120), 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                # Top three predicted classes
                if probabilities is not None:

                    top_indices = np.argsort(
                        probabilities
                    )[-3:][::-1]

                    for i, class_id in enumerate(
                        top_indices
                    ):

                        y = 120 + i * 28

                        probability = float(
                            probabilities[class_id]
                        )

                        label = class_names[
                            int(class_id)
                        ]

                        cv2.rectangle(
                            display,
                            (10, y - 18),
                            (210, y + 5),
                            (40, 40, 40),
                            -1
                        )

                        cv2.rectangle(
                            display,
                            (10, y - 18),
                            (10 + int(200 * probability),
                             y + 5),
                            (70, 110, 50),
                            -1
                        )

                        cv2.putText(
                            display,
                            f"{label}: {probability:.1%}",
                            (15, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 255, 255),
                            1
                        )

                # Buffer progress
                progress = len(sequence) / args.window

                cv2.rectangle(
                    display,
                    (0, height - 8),
                    (int(width * progress), height),
                    (0, 255, 100),
                    -1
                )

                cv2.imshow(
                    "Indian Sign Language Recognition",
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("r"):

                    sequence.clear()

                    flag_sequence.clear()

                    prediction_history.clear()

                    probabilities = None

                    displayed_label = "Reset"

                    displayed_confidence = 0.0

                    frame_counter = 0

                elif key == ord("l"):

                    show_landmarks = not show_landmarks

    finally:

        cap.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
