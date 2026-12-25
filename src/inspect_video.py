from pathlib import Path

import cv2
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "metadata" / "manifest.csv"
)


def main():

    df = pd.read_csv(MANIFEST_PATH)

    sample = df.iloc[0]

    video_path = PROJECT_ROOT / sample["video_path"]

    print(f"Video: {video_path}")
    print(f"Label: {sample['label']}")
    print(f"Class ID: {sample['class_id']}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    try:

        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        duration = frame_count / fps if fps > 0 else 0

        print("\nVIDEO PROPERTIES")
        print("=" * 40)

        print(f"FPS: {fps:.2f}")
        print(f"Frame count: {frame_count}")
        print(f"Width: {width}")
        print(f"Height: {height}")
        print(f"Estimated duration: {duration:.2f} seconds")

        success, frame = cap.read()

        if not success:
            raise RuntimeError("Unable to decode first frame.")

        print("\nFIRST FRAME")
        print("=" * 40)

        print(f"Shape: {frame.shape}")
        print(f"Data type: {frame.dtype}")
        print(f"Minimum pixel value: {frame.min()}")
        print(f"Maximum pixel value: {frame.max()}")

        # Restart video from first frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        delay = max(1, int(1000 / fps)) if fps > 0 else 33

        while True:

            success, frame = cap.read()

            if not success:
                break

            display_frame = cv2.resize(frame, (960, 540))

            cv2.putText(
                display_frame,
                f"Sign: {sample['label']}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "INCLUDE Video Inspection",
                display_frame
            )

            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()