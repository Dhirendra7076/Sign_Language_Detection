
from pathlib import Path

import numpy as np
import pandas as pd

import torch

from torch.utils.data import Dataset, DataLoader

from features import (
    FEATURE_DIM,
    SEQUENCE_LENGTH,
    compute_motion
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"


def augment_features(features):

    features = features.copy()

    coordinates = features[:, :154].copy()

    visibility = features[:, 308:323].copy()

    flags = features[:, 323:327].copy()

    group_sizes = [30, 40, 42, 42]

    # Coordinate scaling
    if np.random.random() < 0.5:

        scale = np.random.uniform(
            0.9, 1.1
        )

        coordinates *= scale

    # Gaussian noise
    if np.random.random() < 0.5:

        noise = np.random.normal(
            0,
            0.005,
            size=coordinates.shape
        ).astype(np.float32)

        coordinates += noise

    # Preserve missing landmark groups
    start = 0

    for group_id, size in enumerate(group_sizes):

        end = start + size

        coordinates[:, start:end] *= (
            flags[:, group_id, None]
        )

        start = end

    # Temporal shift without circular wrapping
    if np.random.random() < 0.3:

        shift = np.random.randint(-3, 4)

        indices = np.clip(
            np.arange(len(coordinates)) - shift,
            0,
            len(coordinates) - 1
        )

        coordinates = coordinates[indices]

        visibility = visibility[indices]

        flags = flags[indices]

    # Recompute motion after augmentation
    motion = compute_motion(
        coordinates,
        flags
    )

    features = np.concatenate([
        coordinates,
        motion,
        visibility,
        flags
    ], axis=1)

    return features.astype(np.float32)


class SignLanguageDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        augment=False
    ):

        self.df = pd.read_csv(manifest_path)

        self.augment = augment

        if self.df.empty:
            raise ValueError("Dataset is empty.")

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        feature_path = (
            PROJECT_ROOT / row["processed_path"]
        )

        features = np.load(
            feature_path
        ).astype(np.float32)

        expected_shape = (
            SEQUENCE_LENGTH,
            FEATURE_DIM
        )

        if features.shape != expected_shape:

            raise ValueError(
                f"Invalid feature shape: "
                f"{features.shape}"
            )

        if self.augment:

            features = augment_features(
                features
            )

        label = int(row["class_id"])

        features = torch.from_numpy(features)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return features, label


def create_dataloaders(
    batch_size=16,
    num_workers=0,
    augment=True
):

    train_dataset = SignLanguageDataset(
        METADATA_DIR / "train.csv",
        augment=augment
    )

    val_dataset = SignLanguageDataset(
        METADATA_DIR / "val.csv",
        augment=False
    )

    test_dataset = SignLanguageDataset(
        METADATA_DIR / "test.csv",
        augment=False
    )

    pin_memory = torch.cuda.is_available()

    generator = torch.Generator()

    generator.manual_seed(42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader


def main():

    train_loader, val_loader, test_loader = (
        create_dataloaders()
    )

    features, labels = next(iter(train_loader))

    print("\nPYTORCH DATA PIPELINE")
    print("=" * 50)

    print(
        f"Training samples: "
        f"{len(train_loader.dataset)}"
    )

    print(
        f"Validation samples: "
        f"{len(val_loader.dataset)}"
    )

    print(
        f"Testing samples: "
        f"{len(test_loader.dataset)}"
    )

    print(f"\nInput batch shape: {features.shape}")
    print(f"Label batch shape: {labels.shape}")

    print(f"Input dtype: {features.dtype}")
    print(f"Label dtype: {labels.dtype}")

    print(f"\nBatch labels: {labels}")

    print(
        f"All features finite: "
        f"{torch.isfinite(features).all().item()}"
    )

    print(
        f"Training batches: {len(train_loader)}"
    )

    print("\nData pipeline ready.")


if __name__ == "__main__":
    main()
