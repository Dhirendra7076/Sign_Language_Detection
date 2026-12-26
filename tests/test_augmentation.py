
from pathlib import Path

import sys

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from augmentation import (
    augment_sequence,
    get_landmark_groups,
    hand_landmark_dropout,
    temporal_warp,
    temporal_shift
)

from features_v2 import (
    preprocess_sequence_v2,
    FEATURE_CONFIGS
)

from dataset_v2 import (
    SignLanguageDatasetV2,
    create_grouped_dataloaders_v2
)


# =====================================================
# 1. AUGMENTATION SHAPE TEST
# =====================================================

def test_augmentation_shapes(
    keypoints,
    flags
):

    rng = np.random.default_rng(42)

    for _ in range(50):

        augmented, new_flags = augment_sequence(

            keypoints,

            flags,

            profile="full",

            rng=rng

        )

        assert augmented.shape == keypoints.shape

        assert new_flags.shape == flags.shape

        assert np.isfinite(augmented).all()

        assert np.isin(
            new_flags,
            [0, 1]
        ).all()

    print(
        "[PASS] Augmentation shapes "
        "and finite values"
    )


# =====================================================
# 2. ORIGINAL DATA PRESERVATION
# =====================================================

def test_original_preservation(
    keypoints,
    flags
):

    original_keypoints = keypoints.copy()

    original_flags = flags.copy()

    rng = np.random.default_rng(42)

    for _ in range(20):

        augment_sequence(

            keypoints,

            flags,

            profile="full",

            rng=rng

        )

    np.testing.assert_array_equal(

        keypoints,

        original_keypoints

    )

    np.testing.assert_array_equal(

        flags,

        original_flags

    )

    print(
        "[PASS] Original data preservation"
    )


# =====================================================
# 3. REPRODUCIBILITY
# =====================================================

def test_reproducibility(
    keypoints,
    flags
):

    first, first_flags = augment_sequence(

        keypoints,

        flags,

        profile="full",

        rng=np.random.default_rng(42)

    )

    second, second_flags = augment_sequence(

        keypoints,

        flags,

        profile="full",

        rng=np.random.default_rng(42)

    )

    np.testing.assert_array_equal(
        first,
        second
    )

    np.testing.assert_array_equal(
        first_flags,
        second_flags
    )

    print("[PASS] Reproducibility")


# =====================================================
# 4. MISSING LANDMARK CONSISTENCY
# =====================================================

def test_missing_consistency(
    keypoints,
    flags
):

    rng = np.random.default_rng(42)

    for _ in range(30):

        augmented, new_flags = augment_sequence(

            keypoints,

            flags,

            profile="full",

            rng=rng

        )

        groups = get_landmark_groups(
            augmented
        )

        for group_id, group in enumerate(groups):

            missing = (
                new_flags[:, group_id] == 0
            )

            assert np.all(
                group[missing] == 0
            )

    print(
        "[PASS] Missing landmark consistency"
    )


# =====================================================
# 5. HAND DROPOUT TEST
# =====================================================

def test_hand_dropout():

    keypoints = np.ones(

        (48, 1662),

        dtype=np.float32

    )

    flags = np.ones(

        (48, 4),

        dtype=np.uint8

    )

    augmented, new_flags = (
        hand_landmark_dropout(

            keypoints.copy(),

            flags.copy(),

            np.random.default_rng(42)

        )
    )

    assert np.sum(new_flags[:, 2:]) < 96

    assert new_flags[:, 2].any()

    assert new_flags[:, 3].any()

    assert np.all(
        new_flags[:, :2] == 1
    )

    groups = get_landmark_groups(
        augmented
    )

    for hand_id in [2, 3]:

        missing = (
            new_flags[:, hand_id] == 0
        )

        assert np.all(
            groups[hand_id][missing] == 0
        )

    print("[PASS] Hand landmark dropout")


# =====================================================
# 6. TEMPORAL TRANSFORMATION TEST
# =====================================================

def test_temporal_transforms():

    keypoints = np.repeat(

        np.arange(
            48,
            dtype=np.float32
        )[:, None],

        1662,

        axis=1

    )

    flags = np.ones(
        (48, 4),
        dtype=np.uint8
    )

    rng = np.random.default_rng(42)

    warped, warped_flags = temporal_warp(

        keypoints,

        flags,

        rng

    )

    assert warped.shape == keypoints.shape

    assert warped_flags.shape == flags.shape

    assert np.all(
        np.diff(warped[:, 0]) >= 0
    )

    assert warped[0, 0] == 0

    assert warped[-1, 0] == 47

    shifted, shifted_flags = temporal_shift(

        keypoints,

        flags,

        rng

    )

    assert shifted.shape == keypoints.shape

    assert shifted_flags.shape == flags.shape

    assert np.all(
        np.diff(shifted[:, 0]) >= 0
    )

    print(
        "[PASS] Temporal order preservation"
    )


# =====================================================
# 7. V2 PREPROCESSING COMPATIBILITY
# =====================================================

def test_preprocessing_compatibility(
    keypoints,
    flags
):

    rng = np.random.default_rng(42)

    for _ in range(20):

        augmented, new_flags = augment_sequence(

            keypoints,

            flags,

            profile="full",

            rng=rng

        )

        features = preprocess_sequence_v2(

            augmented,

            new_flags

        )

        assert features.shape == (48, 521)

        assert np.isfinite(features).all()

        assert np.all(
            features[:, 491:521] >= -1
        )

        assert np.all(
            features[:, 491:521] <= 1
        )

    print(
        "[PASS] V2 preprocessing compatibility"
    )


# =====================================================
# 8. DATASET CONFIGURATION TEST
# =====================================================

def test_dataset_configurations():

    manifest = (

        PROJECT_ROOT

        / "results"

        / "grouped_cv"

        / "fold_1"

        / "train.csv"

    )

    for config, dimension in FEATURE_CONFIGS.items():

        dataset = SignLanguageDatasetV2(

            manifest_path=manifest,

            feature_config=config,

            augmentation_profile="full",

            seed=42

        )

        features, label = dataset[0]

        assert features.shape == (
            48,
            dimension
        )

        assert features.dtype == torch.float32

        assert label.dtype == torch.long

        assert 0 <= label.item() < 8

        print(
            f"[PASS] Dataset {config}: "
            f"{tuple(features.shape)}"
        )


# =====================================================
# 9. VALIDATION DETERMINISM
# =====================================================

def test_validation_determinism():

    manifest = (

        PROJECT_ROOT

        / "results"

        / "grouped_cv"

        / "fold_1"

        / "val.csv"

    )

    dataset = SignLanguageDatasetV2(

        manifest_path=manifest,

        augmentation_profile="none"

    )

    first, first_label = dataset[0]

    second, second_label = dataset[0]

    assert torch.equal(
        first,
        second
    )

    assert torch.equal(
        first_label,
        second_label
    )

    print(
        "[PASS] Validation determinism"
    )


# =====================================================
# 10. DATALOADER TEST
# =====================================================

def test_dataloaders():

    for fold in [1, 2]:

        train_loader, val_loader = (
            create_grouped_dataloaders_v2(

                fold=fold,

                batch_size=16,

                feature_config="v2_c",

                augmentation_profile="full",

                num_workers=0,

                seed=42

            )
        )

        features, labels = next(
            iter(train_loader)
        )

        assert features.shape == (
            16, 48, 521
        )

        assert labels.shape == (16,)

        train_groups = set(
            train_loader.dataset.df[
                "recording_group"
            ]
        )

        val_groups = set(
            val_loader.dataset.df[
                "recording_group"
            ]
        )

        assert not (
            train_groups & val_groups
        )

        print(
            f"[PASS] Fold {fold} DataLoader"
        )

        print(
            "       Training samples:",
            len(train_loader.dataset)
        )

        print(
            "       Validation samples:",
            len(val_loader.dataset)
        )

        print(
            "       Batch shape:",
            tuple(features.shape)
        )


# =====================================================
# MAIN
# =====================================================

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

    print("\nAUGMENTATION V2 TESTS")

    print("=" * 60)

    test_augmentation_shapes(
        keypoints,
        flags
    )

    test_original_preservation(
        keypoints,
        flags
    )

    test_reproducibility(
        keypoints,
        flags
    )

    test_missing_consistency(
        keypoints,
        flags
    )

    test_hand_dropout()

    test_temporal_transforms()

    test_preprocessing_compatibility(
        keypoints,
        flags
    )

    test_dataset_configurations()

    test_validation_determinism()

    test_dataloaders()

    print("\n" + "=" * 60)

    print("ALL AUGMENTATION TESTS PASSED")


if __name__ == "__main__":

    main()
