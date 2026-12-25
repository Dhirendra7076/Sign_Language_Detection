
import numpy as np


SEQUENCE_LENGTH = 48
FEATURE_DIM = 327

# Upper-body and facial pose landmarks
POSE_INDICES = [
    0, 2, 5, 7, 8, 9, 10,
    11, 12, 13, 14, 15, 16,
    23, 24
]

# Selected facial landmarks
FACE_INDICES = [
    1, 4, 10, 152,
    33, 133, 362, 263,
    70, 105, 336, 334,
    61, 291, 13, 14,
    78, 308, 159, 386
]


def unpack_landmarks(keypoints):

    num_frames = len(keypoints)

    pose = keypoints[:, :132].reshape(
        num_frames, 33, 4
    )

    face = keypoints[:, 132:1536].reshape(
        num_frames, 468, 3
    )

    left_hand = keypoints[:, 1536:1599].reshape(
        num_frames, 21, 3
    )

    right_hand = keypoints[:, 1599:1662].reshape(
        num_frames, 21, 3
    )

    return pose, face, left_hand, right_hand


def normalize_landmarks(keypoints, flags):

    pose, face, left_hand, right_hand = (
        unpack_landmarks(keypoints)
    )

    # Shoulder coordinates
    left_shoulder = pose[:, 11, :2]
    right_shoulder = pose[:, 12, :2]

    # Shoulder midpoint
    centers = (
        left_shoulder + right_shoulder
    ) / 2.0

    # Shoulder width
    scales = np.linalg.norm(
        left_shoulder - right_shoulder,
        axis=1
    )

    valid_pose = (
        (flags[:, 0] == 1)
        & (pose[:, 11, 3] > 0.5)
        & (pose[:, 12, 3] > 0.5)
        & (scales > 1e-4)
    )

    if not valid_pose.any():
        raise ValueError(
            "No valid shoulder landmarks found."
        )

    # Stable scale for the entire sequence
    scale = np.median(scales[valid_pose])

    # Interpolate missing shoulder centers
    frame_indices = np.arange(len(keypoints))

    valid_indices = frame_indices[valid_pose]

    for axis in range(2):

        centers[:, axis] = np.interp(
            frame_indices,
            valid_indices,
            centers[valid_pose, axis]
        )

    groups = [
        pose[:, POSE_INDICES, :2],
        face[:, FACE_INDICES, :2],
        left_hand[:, :, :2],
        right_hand[:, :, :2]
    ]

    normalized_groups = []

    for group_id, group in enumerate(groups):

        normalized = (
            group - centers[:, None, :]
        ) / scale

        # Keep undetected groups at zero
        normalized[flags[:, group_id] == 0] = 0

        normalized_groups.append(
            normalized.reshape(len(keypoints), -1)
        )

    coordinates = np.concatenate(
        normalized_groups,
        axis=1
    )

    visibility = pose[
        :, POSE_INDICES, 3
    ].copy()

    visibility[flags[:, 0] == 0] = 0

    return coordinates, visibility


def temporal_resample(array, target_length):

    if len(array) == 0:
        raise ValueError("Empty sequence.")

    indices = np.linspace(
        0,
        len(array) - 1,
        target_length
    )

    indices = np.round(indices).astype(int)

    return array[indices]


def compute_motion(coordinates, flags):

    motion = np.zeros_like(coordinates)

    motion[1:] = (
        coordinates[1:] - coordinates[:-1]
    )

    # Coordinate dimensions per landmark group
    group_sizes = [30, 40, 42, 42]

    start = 0

    for group_id, size in enumerate(group_sizes):

        end = start + size

        valid = (
            (flags[1:, group_id] == 1)
            & (flags[:-1, group_id] == 1)
        )

        motion[1:, start:end] *= valid[:, None]

        start = end

    return motion


def preprocess_sequence(
    keypoints,
    flags,
    target_length=SEQUENCE_LENGTH
):

    keypoints = np.asarray(
        keypoints,
        dtype=np.float32
    )

    flags = np.asarray(
        flags,
        dtype=np.uint8
    )

    if keypoints.ndim != 2:
        raise ValueError("Invalid keypoint dimensions.")

    if keypoints.shape[1] != 1662:
        raise ValueError("Expected 1662 raw features.")

    if flags.shape != (len(keypoints), 4):
        raise ValueError("Invalid detection flags.")

    if len(keypoints) == 0:
        raise ValueError("Empty sequence.")

    coordinates, visibility = normalize_landmarks(
        keypoints,
        flags
    )

    coordinates = temporal_resample(
        coordinates,
        target_length
    )

    visibility = temporal_resample(
        visibility,
        target_length
    )

    flags = temporal_resample(
        flags,
        target_length
    )

    motion = compute_motion(
        coordinates,
        flags
    )

    features = np.concatenate([
        coordinates,
        motion,
        visibility,
        flags.astype(np.float32)
    ], axis=1)

    features = features.astype(np.float32)

    expected_shape = (
        target_length,
        FEATURE_DIM
    )

    if features.shape != expected_shape:

        raise ValueError(
            f"Expected {expected_shape}, "
            f"received {features.shape}"
        )

    if not np.isfinite(features).all():
        raise ValueError("Non-finite features detected.")

    return features
