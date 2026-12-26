
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from features import preprocess_sequence

from features_v2 import (
    preprocess_sequence_v2,
    normalize_hand,
    compute_bone_vectors,
    compute_joint_angles,
    FEATURE_CONFIGS
)


def test_feature_shapes(keypoints, flags):

    for config, dimension in FEATURE_CONFIGS.items():

        features = preprocess_sequence_v2(
            keypoints,
            flags,
            feature_config=config
        )

        assert features.shape == (48, dimension)

        assert features.dtype == np.float32

        assert np.isfinite(features).all()

        print(
            f"[PASS] {config}: "
            f"{features.shape}"
        )


def test_v1_compatibility(keypoints, flags):

    original = preprocess_sequence(
        keypoints,
        flags
    )

    updated = preprocess_sequence_v2(
        keypoints,
        flags
    )

    np.testing.assert_allclose(
        original,
        updated[:, :327],
        atol=1e-6
    )

    print("[PASS] V1 feature compatibility")


def test_hand_translation_and_scale():

    rng = np.random.default_rng(42)

    hand = rng.random(
        (48, 21, 3)
    ).astype(np.float32)

    flags = np.ones(
        48,
        dtype=bool
    )

    original = normalize_hand(
        hand,
        flags
    )

    transformed = hand.copy()

    transformed[:, :, :2] = (
        transformed[:, :, :2] * 1.5
        + np.array([0.2, 0.3])
    )

    normalized = normalize_hand(
        transformed,
        flags
    )

    np.testing.assert_allclose(
        original,
        normalized,
        atol=1e-5
    )

    print(
        "[PASS] Hand translation "
        "and scale invariance"
    )


def test_missing_hand():

    hand = np.zeros(
        (48, 21, 3),
        dtype=np.float32
    )

    flags = np.zeros(
        48,
        dtype=bool
    )

    normalized = normalize_hand(
        hand,
        flags
    )

    bones = compute_bone_vectors(
        normalized,
        flags
    )

    angles = compute_joint_angles(
        normalized,
        flags
    )

    assert np.all(normalized == 0)

    assert np.all(bones == 0)

    assert np.all(angles == 0)

    print("[PASS] Missing hand handling")


def test_partial_hand_dropout(keypoints, flags):

    modified_flags = flags.copy()

    modified_flags[:, 2] = 0

    features = preprocess_sequence_v2(
        keypoints,
        modified_flags
    )

    assert np.all(
        features[:, 327:369] == 0
    )

    assert np.all(
        features[:, 411:451] == 0
    )

    assert np.all(
        features[:, 491:506] == 0
    )

    print("[PASS] Left-hand masking")


def test_joint_angle_range(keypoints, flags):

    features = preprocess_sequence_v2(
        keypoints,
        flags
    )

    angles = features[:, 491:521]

    assert np.all(angles >= -1.0)

    assert np.all(angles <= 1.0)

    print("[PASS] Joint angle range")


def test_known_joint_angle():

    hand = np.zeros(
        (1, 21, 2),
        dtype=np.float32
    )

    flags = np.array(
        [True]
    )

    # A straight joint has cosine -1.

    hand[0, 0] = [0, 0]

    hand[0, 1] = [1, 0]

    hand[0, 2] = [2, 0]

    angles = compute_joint_angles(
        hand,
        flags
    )

    np.testing.assert_allclose(
        angles[0, 0],
        -1.0,
        atol=1e-6
    )

    # A right-angle joint has cosine 0.

    hand[0, 2] = [1, 1]

    angles = compute_joint_angles(
        hand,
        flags
    )

    np.testing.assert_allclose(
        angles[0, 0],
        0.0,
        atol=1e-6
    )

    print("[PASS] Known joint angles")


def main():

    manifest = pd.read_csv(
        PROJECT_ROOT
        / "data"
        / "metadata"
        / "keypoint_manifest.csv"
    )

    sample_path = (
        PROJECT_ROOT
        / manifest.iloc[0]["keypoint_path"]
    )

    with np.load(sample_path) as data:

        keypoints = data["keypoints"]

        flags = data["detection_flags"]

    print("\nFEATURE ENGINEERING V2 TESTS")
    print("=" * 60)

    print("Sample:", sample_path.name)

    print("Raw shape:", keypoints.shape)

    test_feature_shapes(keypoints, flags)

    test_v1_compatibility(keypoints, flags)

    test_hand_translation_and_scale()

    test_missing_hand()

    test_partial_hand_dropout(keypoints, flags)

    test_joint_angle_range(keypoints, flags)

    test_known_joint_angle()

    print("\n" + "=" * 60)

    print("ALL FEATURE V2 TESTS PASSED")


if __name__ == "__main__":

    main()
