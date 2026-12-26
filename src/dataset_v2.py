
from pathlib import Path

import numpy as np
import pandas as pd

import torch

from torch.utils.data import (
    Dataset,
    DataLoader
)

from features_v2 import (
    preprocess_sequence_v2,
    FEATURE_CONFIGS,
    SEQUENCE_LENGTH
)

from augmentation import (
    augment_sequence,
    AUGMENTATION_PROFILES
)


PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

METADATA_DIR = (
    PROJECT_ROOT / "data" / "metadata"
)

V2_MANIFEST = (
    METADATA_DIR
    / "processed_manifest_v2.csv"
)


# =====================================================
# 1. PYTORCH DATASET
# =====================================================

class SignLanguageDatasetV2(Dataset):

    def __init__(
        self,
        manifest_path,
        feature_config="v2_c",
        augmentation_profile="none",
        seed=42
    ):

        if feature_config not in FEATURE_CONFIGS:

            raise ValueError(
                f"Unknown feature configuration: "
                f"{feature_config}"
            )

        if (
            augmentation_profile
            not in AUGMENTATION_PROFILES
        ):

            raise ValueError(
                f"Unknown augmentation profile: "
                f"{augmentation_profile}"
            )

        self.feature_config = feature_config

        self.feature_dim = FEATURE_CONFIGS[
            feature_config
        ]

        self.augmentation_profile = (
            augmentation_profile
        )

        self.seed = seed

        self.rng = None

        self.rng_worker_id = None

        split_df = pd.read_csv(
            manifest_path
        )

        v2_df = pd.read_csv(
            V2_MANIFEST
        )

        if split_df["video_path"].duplicated().any():

            raise ValueError(
                "Duplicate videos in split manifest."
            )

        if v2_df["video_path"].duplicated().any():

            raise ValueError(
                "Duplicate videos in V2 manifest."
            )

        # Existing split manifests contain
        # V1 processed paths. Replace those
        # paths with their V2 equivalents.

        split_df = split_df.drop(
            columns=[
                "processed_path",
                "processed_feature_dim",
                "feature_version",
                "keypoint_path"
            ],
            errors="ignore"
        )

        feature_columns = [

            "video_path",
            "class_id",
            "processed_path",
            "keypoint_path",
            "processed_feature_dim"

        ]

        self.df = split_df.merge(
            v2_df[feature_columns],
            on="video_path",
            how="left",
            validate="one_to_one",
            suffixes=("", "_v2")
        )

        if self.df["processed_path"].isna().any():

            raise ValueError(
                "Missing V2 processed feature paths."
            )

        if self.df["keypoint_path"].isna().any():

            raise ValueError(
                "Missing raw landmark paths."
            )

        if "class_id_v2" in self.df.columns:

            if not (
                self.df["class_id"]
                == self.df["class_id_v2"]
            ).all():

                raise ValueError(
                    "Class mapping mismatch."
                )

            self.df = self.df.drop(
                columns=["class_id_v2"]
            )

        self.df = self.df.reset_index(
            drop=True
        )

    def __len__(self):

        return len(self.df)

    # -------------------------------------------------
    # Random generator management
    # -------------------------------------------------

    def get_rng(self):

        worker_info = (
            torch.utils.data.get_worker_info()
        )

        worker_id = (

            -1

            if worker_info is None

            else worker_info.id

        )

        if (
            self.rng is None
            or self.rng_worker_id != worker_id
        ):

            worker_seed = (

                self.seed

                if worker_info is None

                else worker_info.seed

            )

            self.rng = np.random.default_rng(
                worker_seed
            )

            self.rng_worker_id = worker_id

        return self.rng

    # -------------------------------------------------
    # Load cached features
    # -------------------------------------------------

    def load_cached_features(self, row):

        path = (
            PROJECT_ROOT
            / row["processed_path"]
        )

        features = np.load(
            path,
            allow_pickle=False
        )

        if features.shape != (
            SEQUENCE_LENGTH,
            FEATURE_CONFIGS["v2_c"]
        ):

            raise ValueError(
                f"Invalid cached feature shape: "
                f"{features.shape}"
            )

        # Each feature configuration is a
        # prefix of the complete V2 vector.

        return features[
            :, :self.feature_dim
        ].copy()

    # -------------------------------------------------
    # Load and augment raw landmarks
    # -------------------------------------------------

    def load_augmented_features(self, row):

        path = (
            PROJECT_ROOT
            / row["keypoint_path"]
        )

        with np.load(
            path,
            allow_pickle=False
        ) as data:

            keypoints = data["keypoints"]

            flags = data["detection_flags"]

        augmented_keypoints, augmented_flags = (
            augment_sequence(
                keypoints,
                flags,
                profile=self.augmentation_profile,
                rng=self.get_rng()
            )
        )

        try:

            features = preprocess_sequence_v2(
                augmented_keypoints,
                augmented_flags,
                feature_config=self.feature_config
            )

        except ValueError as error:

            # A temporal transformation may
            # remove the few frames containing
            # valid shoulder detections.

            if (
                "No valid shoulder landmarks"
                not in str(error)
            ):

                raise

            # Fall back to the original sample.

            features = preprocess_sequence_v2(
                keypoints,
                flags,
                feature_config=self.feature_config
            )

        return features

    # -------------------------------------------------
    # Retrieve one sample
    # -------------------------------------------------

    def __getitem__(self, index):

        row = self.df.iloc[index]

        if self.augmentation_profile == "none":

            features = (
                self.load_cached_features(row)
            )

        else:

            features = (
                self.load_augmented_features(row)
            )

        expected_shape = (
            SEQUENCE_LENGTH,
            self.feature_dim
        )

        if features.shape != expected_shape:

            raise ValueError(
                f"Expected {expected_shape}, "
                f"received {features.shape}"
            )

        if not np.isfinite(features).all():

            raise ValueError(
                "Non-finite features detected."
            )

        features = torch.from_numpy(
            np.ascontiguousarray(
                features,
                dtype=np.float32
            )
        )

        label = torch.tensor(
            int(row["class_id"]),
            dtype=torch.long
        )

        return features, label


# =====================================================
# 2. GROUPED DATALOADERS
# =====================================================

def create_grouped_dataloaders_v2(
    fold,
    batch_size=16,
    feature_config="v2_c",
    augmentation_profile="full",
    num_workers=0,
    seed=42
):

    if fold not in [1, 2]:

        raise ValueError(
            "Expected grouped fold 1 or 2."
        )

    fold_dir = (

        PROJECT_ROOT

        / "results"

        / "grouped_cv"

        / f"fold_{fold}"

    )

    train_path = (
        fold_dir / "train.csv"
    )

    val_path = (
        fold_dir / "val.csv"
    )

    train_dataset = SignLanguageDatasetV2(

        manifest_path=train_path,

        feature_config=feature_config,

        augmentation_profile=augmentation_profile,

        seed=seed

    )

    val_dataset = SignLanguageDatasetV2(

        manifest_path=val_path,

        feature_config=feature_config,

        augmentation_profile="none",

        seed=seed

    )

    # Verify recording-group separation.

    train_groups = set(
        train_dataset.df["recording_group"]
    )

    val_groups = set(
        val_dataset.df["recording_group"]
    )

    if train_groups & val_groups:

        raise ValueError(
            "Recording-group leakage detected."
        )

    train_videos = set(
        train_dataset.df["video_path"]
    )

    val_videos = set(
        val_dataset.df["video_path"]
    )

    if train_videos & val_videos:

        raise ValueError(
            "Video overlap detected."
        )

    train_classes = set(
        train_dataset.df["class_id"]
    )

    val_classes = set(
        val_dataset.df["class_id"]
    )

    if train_classes != val_classes:

        raise ValueError(
            "Class coverage mismatch."
        )

    generator = torch.Generator()

    generator.manual_seed(seed)

    pin_memory = (
        torch.cuda.is_available()
    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=batch_size,

        shuffle=True,

        num_workers=num_workers,

        pin_memory=pin_memory,

        generator=generator,

        persistent_workers=(num_workers > 0)

    )

    val_loader = DataLoader(

        val_dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=num_workers,

        pin_memory=pin_memory,

        persistent_workers=(num_workers > 0)

    )

    return train_loader, val_loader