
import numpy as np

from features import (
    preprocess_sequence as preprocess_v1,
    unpack_landmarks,
    temporal_resample,
    SEQUENCE_LENGTH
)


# =====================================================
# 1. FEATURE CONFIGURATION
# =====================================================

V1_FEATURE_DIM = 327

HAND_COORD_DIM = 84

BONE_VECTOR_DIM = 80

JOINT_ANGLE_DIM = 30

FEATURE_DIM = (
    V1_FEATURE_DIM
    + HAND_COORD_DIM
    + BONE_VECTOR_DIM
    + JOINT_ANGLE_DIM
)

EPSILON = 1e-6


FEATURE_CONFIGS = {
    "v1": 327,
    "v2_a": 411,
    "v2_b": 491,
    "v2_c": 521
}


# =====================================================
# 2. HAND SKELETON CONNECTIONS
# =====================================================

HAND_CONNECTIONS = [

    # Thumb
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    # Index finger
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    # Middle finger
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    # Ring finger
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    # Little finger
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20)
]


# =====================================================
# 3. JOINT ANGLE DEFINITIONS
# =====================================================

JOINT_TRIPLETS = [

    # Thumb
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),

    # Index finger
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),

    # Middle finger
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),

    # Ring finger
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),

    # Little finger
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20)
]


# =====================================================
# 4. HAND-CENTRIC NORMALIZATION
# =====================================================

def normalize_hand(hand_landmarks, valid_flags):

    coordinates = hand_landmarks[:, :, :2].copy()

    valid_flags = np.asarray(
        valid_flags,
        dtype=bool
    )

    wrist = coordinates[:, 0:1, :]

    centered = coordinates - wrist

    palm_sizes = np.linalg.norm(
        centered[:, 9, :],
        axis=1
    )

    valid_scale = (
        valid_flags
        & (palm_sizes > EPSILON)
    )

    normalized = np.zeros_like(
        coordinates,
        dtype=np.float32
    )

    if not valid_scale.any():

        return normalized

    scale = np.median(
        palm_sizes[valid_scale]
    )

    normalized[valid_flags] = (
        centered[valid_flags] / scale
    )

    return normalized


# =====================================================
# 5. BONE VECTOR EXTRACTION
# =====================================================

def compute_bone_vectors(
    normalized_hand,
    valid_flags
):

    num_frames = len(normalized_hand)

    bone_vectors = np.zeros(
        (num_frames, len(HAND_CONNECTIONS), 2),
        dtype=np.float32
    )

    for index, (start, end) in enumerate(
        HAND_CONNECTIONS
    ):

        bone_vectors[:, index, :] = (
            normalized_hand[:, end, :]
            - normalized_hand[:, start, :]
        )

    bone_vectors[~valid_flags] = 0

    return bone_vectors.reshape(
        num_frames,
        -1
    )


# =====================================================
# 6. JOINT ANGLE EXTRACTION
# =====================================================

def compute_joint_angles(
    normalized_hand,
    valid_flags
):

    num_frames = len(normalized_hand)

    angles = np.zeros(
        (num_frames, len(JOINT_TRIPLETS)),
        dtype=np.float32
    )

    for index, (a, b, c) in enumerate(
        JOINT_TRIPLETS
    ):

        vector_u = (
            normalized_hand[:, a, :]
            - normalized_hand[:, b, :]
        )

        vector_v = (
            normalized_hand[:, c, :]
            - normalized_hand[:, b, :]
        )

        dot_product = np.sum(
            vector_u * vector_v,
            axis=1
        )

        norm_u = np.linalg.norm(
            vector_u,
            axis=1
        )

        norm_v = np.linalg.norm(
            vector_v,
            axis=1
        )

        denominator = norm_u * norm_v

        valid = (
            valid_flags
            & (denominator > EPSILON)
        )

        angles[valid, index] = (
            dot_product[valid]
            / denominator[valid]
        )

    angles = np.clip(
        angles,
        -1.0,
        1.0
    )

    angles[~valid_flags] = 0

    return angles


# =====================================================
# 7. EXTRACT FEATURES FOR ONE HAND
# =====================================================

def extract_hand_features(
    hand_landmarks,
    valid_flags
):

    valid_flags = np.asarray(
        valid_flags,
        dtype=bool
    )

    normalized = normalize_hand(
        hand_landmarks,
        valid_flags
    )

    hand_coordinates = normalized.reshape(
        len(normalized),
        -1
    )

    bone_vectors = compute_bone_vectors(
        normalized,
        valid_flags
    )

    joint_angles = compute_joint_angles(
        normalized,
        valid_flags
    )

    return (
        hand_coordinates,
        bone_vectors,
        joint_angles
    )


# =====================================================
# 8. COMPLETE V2 PREPROCESSING PIPELINE
# =====================================================

def preprocess_sequence_v2(
    keypoints,
    flags,
    target_length=SEQUENCE_LENGTH,
    feature_config="v2_c"
):

    if feature_config not in FEATURE_CONFIGS:

        raise ValueError(
            f"Unknown feature configuration: "
            f"{feature_config}"
        )

    keypoints = np.asarray(
        keypoints,
        dtype=np.float32
    )

    flags = np.asarray(
        flags,
        dtype=np.uint8
    )

    if keypoints.ndim != 2:

        raise ValueError(
            "Keypoints must be a 2D array."
        )

    if keypoints.shape[1] != 1662:

        raise ValueError(
            "Expected 1662 raw landmark features."
        )

    if flags.shape != (len(keypoints), 4):

        raise ValueError(
            "Invalid detection flags."
        )

    if len(keypoints) == 0:

        raise ValueError(
            "Empty landmark sequence."
        )

    if not np.isfinite(keypoints).all():

        raise ValueError(
            "Non-finite raw landmarks."
        )

    if not np.isin(flags, [0, 1]).all():

        raise ValueError(
            "Detection flags must be binary."
        )

    # Existing V1 features.

    base_features = preprocess_v1(
        keypoints,
        flags,
        target_length=target_length
    )

    if feature_config == "v1":

        return base_features

    # Extract original hand landmarks.

    _, _, left_hand, right_hand = (
        unpack_landmarks(keypoints)
    )

    left_valid = flags[:, 2] == 1

    right_valid = flags[:, 3] == 1

    # Left-hand features.

    left_coords, left_bones, left_angles = (
        extract_hand_features(
            left_hand,
            left_valid
        )
    )

    # Right-hand features.

    right_coords, right_bones, right_angles = (
        extract_hand_features(
            right_hand,
            right_valid
        )
    )

    # Combine both hands.

    hand_coordinates = np.concatenate(
        [left_coords, right_coords],
        axis=1
    )

    bone_vectors = np.concatenate(
        [left_bones, right_bones],
        axis=1
    )

    joint_angles = np.concatenate(
        [left_angles, right_angles],
        axis=1
    )

    # Apply the same temporal sampling as V1.

    hand_coordinates = temporal_resample(
        hand_coordinates,
        target_length
    )

    bone_vectors = temporal_resample(
        bone_vectors,
        target_length
    )

    joint_angles = temporal_resample(
        joint_angles,
        target_length
    )

    feature_groups = [
        base_features,
        hand_coordinates
    ]

    if feature_config in ["v2_b", "v2_c"]:

        feature_groups.append(
            bone_vectors
        )

    if feature_config == "v2_c":

        feature_groups.append(
            joint_angles
        )

    features = np.concatenate(
        feature_groups,
        axis=1
    ).astype(np.float32)

    expected_shape = (
        target_length,
        FEATURE_CONFIGS[feature_config]
    )

    if features.shape != expected_shape:

        raise ValueError(
            f"Expected {expected_shape}, "
            f"received {features.shape}"
        )

    if not np.isfinite(features).all():

        raise ValueError(
            "Non-finite V2 features detected."
        )

    return features
