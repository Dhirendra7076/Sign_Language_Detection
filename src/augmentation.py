
import numpy as np


# =====================================================
# 1. CONFIGURATION
# =====================================================

AUGMENTATION_PROFILES = {

    "none": {
        "scale": 0.0,
        "noise": 0.0,
        "rotation": 0.0,
        "shift": 0.0,
        "warp": 0.0,
        "dropout": 0.0
    },

    "basic": {
        "scale": 0.3,
        "noise": 0.5,
        "rotation": 0.3,
        "shift": 0.3,
        "warp": 0.0,
        "dropout": 0.0
    },

    "dropout": {
        "scale": 0.3,
        "noise": 0.5,
        "rotation": 0.3,
        "shift": 0.3,
        "warp": 0.0,
        "dropout": 0.4
    },

    "full": {
        "scale": 0.3,
        "noise": 0.5,
        "rotation": 0.3,
        "shift": 0.3,
        "warp": 0.4,
        "dropout": 0.4
    }
}


# =====================================================
# 2. LANDMARK GROUP VIEWS
# =====================================================

def get_landmark_groups(keypoints):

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

    return [
        pose,
        face,
        left_hand,
        right_hand
    ]


# =====================================================
# 3. SPATIAL SCALING
# =====================================================

def spatial_scale(
    keypoints,
    flags,
    rng,
    scale_range=(0.9, 1.1)
):

    scale = rng.uniform(
        *scale_range
    )

    center = np.array(
        [0.5, 0.5],
        dtype=np.float32
    )

    groups = get_landmark_groups(
        keypoints
    )

    for group_id, group in enumerate(groups):

        valid = flags[:, group_id] == 1

        group[valid, :, :2] = (
            center
            + scale * (
                group[valid, :, :2] - center
            )
        )

    return keypoints


# =====================================================
# 4. COORDINATE NOISE
# =====================================================

def add_coordinate_noise(
    keypoints,
    flags,
    rng,
    noise_std=0.002
):

    groups = get_landmark_groups(
        keypoints
    )

    for group_id, group in enumerate(groups):

        valid = flags[:, group_id] == 1

        coordinates = group[valid, :, :2]

        noise = rng.normal(
            loc=0.0,
            scale=noise_std,
            size=coordinates.shape
        ).astype(np.float32)

        group[valid, :, :2] = (
            coordinates + noise
        )

    return keypoints


# =====================================================
# 5. SPATIAL ROTATION
# =====================================================

def spatial_rotation(
    keypoints,
    flags,
    rng,
    max_degrees=5.0
):

    angle = np.deg2rad(
        rng.uniform(
            -max_degrees,
            max_degrees
        )
    )

    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)]
        ],
        dtype=np.float32
    )

    center = np.array(
        [0.5, 0.5],
        dtype=np.float32
    )

    groups = get_landmark_groups(
        keypoints
    )

    for group_id, group in enumerate(groups):

        valid = flags[:, group_id] == 1

        coordinates = (
            group[valid, :, :2] - center
        )

        group[valid, :, :2] = (
            coordinates @ rotation.T
            + center
        )

    return keypoints


# =====================================================
# 6. NONLINEAR TEMPORAL WARPING
# =====================================================

def temporal_warp(
    keypoints,
    flags,
    rng,
    gamma_range=(0.8, 1.25)
):

    num_frames = len(keypoints)

    if num_frames < 2:

        return keypoints, flags

    gamma = rng.uniform(
        *gamma_range
    )

    timeline = np.linspace(
        0.0,
        1.0,
        num_frames
    )

    warped_timeline = (
        timeline ** gamma
    )

    indices = np.round(
        warped_timeline
        * (num_frames - 1)
    ).astype(np.int64)

    indices = np.clip(
        indices,
        0,
        num_frames - 1
    )

    return (
        keypoints[indices].copy(),
        flags[indices].copy()
    )


# =====================================================
# 7. TEMPORAL SHIFTING
# =====================================================

def temporal_shift(
    keypoints,
    flags,
    rng,
    max_shift_ratio=0.05
):

    num_frames = len(keypoints)

    max_shift = int(
        num_frames * max_shift_ratio
    )

    if max_shift < 1:

        return keypoints, flags

    shift = rng.integers(
        -max_shift,
        max_shift + 1
    )

    indices = np.arange(
        num_frames
    ) - shift

    indices = np.clip(
        indices,
        0,
        num_frames - 1
    )

    return (
        keypoints[indices].copy(),
        flags[indices].copy()
    )


# =====================================================
# 8. HAND LANDMARK DROPOUT
# =====================================================

def hand_landmark_dropout(
    keypoints,
    flags,
    rng,
    dropout_range=(0.05, 0.20)
):

    num_frames = len(keypoints)

    if num_frames < 2:

        return keypoints, flags

    # Select a hand that is detected
    # in at least one frame.

    available_hands = [

        hand_id

        for hand_id in [2, 3]

        if flags[:, hand_id].any()

    ]

    if not available_hands:

        return keypoints, flags

    hand_id = int(
        rng.choice(available_hands)
    )

    dropout_ratio = rng.uniform(
        *dropout_range
    )

    dropout_length = max(
        1,
        int(num_frames * dropout_ratio)
    )

    dropout_length = min(
        dropout_length,
        num_frames - 1
    )

    # Choose a detected frame as the
    # center of the dropout segment.

    detected_frames = np.flatnonzero(
        flags[:, hand_id]
    )

    center = int(
        rng.choice(detected_frames)
    )

    start = max(
        0,
        center - dropout_length // 2
    )

    start = min(
        start,
        num_frames - dropout_length
    )

    end = start + dropout_length

    # Avoid removing every detected frame
    # of the selected hand.

    remaining_flags = (
        flags[:, hand_id].copy()
    )

    remaining_flags[start:end] = 0

    if not remaining_flags.any():

        return keypoints, flags

    groups = get_landmark_groups(
        keypoints
    )

    groups[hand_id][start:end] = 0

    flags[start:end, hand_id] = 0

    return keypoints, flags


# =====================================================
# 9. ENFORCE MISSING LANDMARK CONSISTENCY
# =====================================================

def enforce_missing_landmarks(
    keypoints,
    flags
):

    groups = get_landmark_groups(
        keypoints
    )

    for group_id, group in enumerate(groups):

        missing = flags[:, group_id] == 0

        group[missing] = 0

    return keypoints


# =====================================================
# 10. COMPLETE AUGMENTATION PIPELINE
# =====================================================

def augment_sequence(
    keypoints,
    flags,
    profile="full",
    rng=None
):

    if profile not in AUGMENTATION_PROFILES:

        raise ValueError(
            f"Unknown augmentation profile: "
            f"{profile}"
        )

    if rng is None:

        rng = np.random.default_rng()

    keypoints = np.array(
        keypoints,
        dtype=np.float32,
        copy=True,
        order="C"
    )

    flags = np.array(
        flags,
        dtype=np.uint8,
        copy=True,
        order="C"
    )

    if (
        keypoints.ndim != 2
        or keypoints.shape[1] != 1662
        or len(keypoints) == 0
    ):

        raise ValueError(
            "Invalid raw landmark shape."
        )

    if flags.shape != (len(keypoints), 4):

        raise ValueError(
            "Invalid detection flags."
        )

    if not np.isin(flags, [0, 1]).all():

        raise ValueError(
            "Detection flags must be binary."
        )

    config = AUGMENTATION_PROFILES[
        profile
    ]

    if profile == "none":

        return keypoints, flags

    # Temporal transformations first.

    if rng.random() < config["warp"]:

        keypoints, flags = temporal_warp(
            keypoints,
            flags,
            rng
        )

    if rng.random() < config["shift"]:

        keypoints, flags = temporal_shift(
            keypoints,
            flags,
            rng
        )

    # Spatial transformations.

    if rng.random() < config["scale"]:

        keypoints = spatial_scale(
            keypoints,
            flags,
            rng
        )

    if rng.random() < config["rotation"]:

        keypoints = spatial_rotation(
            keypoints,
            flags,
            rng
        )

    if rng.random() < config["noise"]:

        keypoints = add_coordinate_noise(
            keypoints,
            flags,
            rng
        )

    # Simulate tracking failures.

    if rng.random() < config["dropout"]:

        keypoints, flags = hand_landmark_dropout(
            keypoints,
            flags,
            rng
        )

    keypoints = enforce_missing_landmarks(
        keypoints,
        flags
    )

    if not np.isfinite(keypoints).all():

        raise ValueError(
            "Non-finite augmented landmarks."
        )

    return keypoints, flags
