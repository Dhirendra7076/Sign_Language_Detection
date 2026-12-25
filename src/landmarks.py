
import cv2
import numpy as np
import mediapipe as mp


mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

FEATURE_DIM = 1662


def create_holistic():

    return mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def process_frame(frame, holistic):

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    rgb_frame.flags.writeable = False

    results = holistic.process(rgb_frame)

    return results


def extract_keypoints(results):

    # Pose landmarks: 33 x 4 = 132

    pose = (
        np.array([
            [
                lm.x,
                lm.y,
                lm.z,
                lm.visibility
            ]
            for lm in results.pose_landmarks.landmark
        ], dtype=np.float32).flatten()

        if results.pose_landmarks
        else np.zeros(132, dtype=np.float32)
    )

    # Face landmarks: 468 x 3 = 1404

    face = (
        np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.face_landmarks.landmark
        ], dtype=np.float32).flatten()

        if results.face_landmarks
        else np.zeros(1404, dtype=np.float32)
    )

    # Left hand landmarks: 21 x 3 = 63

    left_hand = (
        np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.left_hand_landmarks.landmark
        ], dtype=np.float32).flatten()

        if results.left_hand_landmarks
        else np.zeros(63, dtype=np.float32)
    )

    # Right hand landmarks: 21 x 3 = 63

    right_hand = (
        np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.right_hand_landmarks.landmark
        ], dtype=np.float32).flatten()

        if results.right_hand_landmarks
        else np.zeros(63, dtype=np.float32)
    )

    keypoints = np.concatenate([
        pose,
        face,
        left_hand,
        right_hand
    ])

    if keypoints.shape != (FEATURE_DIM,):
        raise ValueError(
            f"Unexpected feature shape: {keypoints.shape}"
        )

    return keypoints


def detection_flags(results):

    return np.array([
        results.pose_landmarks is not None,
        results.face_landmarks is not None,
        results.left_hand_landmarks is not None,
        results.right_hand_landmarks is not None
    ], dtype=np.uint8)


def draw_landmarks(frame, results):

    mp_drawing.draw_landmarks(
        frame,
        results.face_landmarks,
        mp_holistic.FACEMESH_CONTOURS,
        landmark_drawing_spec=None,
        connection_drawing_spec=(
            mp_styles.get_default_face_mesh_contours_style()
        )
    )

    mp_drawing.draw_landmarks(
        frame,
        results.pose_landmarks,
        mp_holistic.POSE_CONNECTIONS,
        landmark_drawing_spec=(
            mp_styles.get_default_pose_landmarks_style()
        )
    )

    mp_drawing.draw_landmarks(
        frame,
        results.left_hand_landmarks,
        mp_holistic.HAND_CONNECTIONS
    )

    mp_drawing.draw_landmarks(
        frame,
        results.right_hand_landmarks,
        mp_holistic.HAND_CONNECTIONS
    )

    return frame
