
from pathlib import Path
from itertools import combinations
from collections import Counter
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from features import FEATURE_DIM, SEQUENCE_LENGTH


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

RESULTS_DIR = PROJECT_ROOT / "results"

CV_DIR = RESULTS_DIR / "cross_validation"

OUTPUT_DIR = RESULTS_DIR / "diagnostics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


FINDINGS = []
FILE_HASH_CACHE = {}
FEATURE_CACHE = {}


# =====================================================
# 1. REPORTING
# =====================================================

def report(level, check, message):

    FINDINGS.append({
        "level": level,
        "check": check,
        "message": str(message)
    })

    print(f"[{level}] {check}: {message}")


def section(name):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)


# =====================================================
# 2. HASHING
# =====================================================

def hash_file(path):

    path = path.resolve()

    if path in FILE_HASH_CACHE:
        return FILE_HASH_CACHE[path]

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha.update(chunk)

    digest = sha.hexdigest()

    FILE_HASH_CACHE[path] = digest

    return digest


def hash_array(array):

    array = np.ascontiguousarray(array)

    sha = hashlib.sha256()

    sha.update(str(array.shape).encode())

    sha.update(str(array.dtype).encode())

    sha.update(array.tobytes())

    return sha.hexdigest()


def load_feature(relative_path):

    path = (PROJECT_ROOT / relative_path).resolve()

    if path not in FEATURE_CACHE:

        FEATURE_CACHE[path] = np.load(
            path,
            allow_pickle=False
        )

    return FEATURE_CACHE[path]


# =====================================================
# 3. LOAD DATASET SPLITS
# =====================================================

def load_splits():

    splits = {}

    for name in ["train", "val", "test"]:

        path = METADATA_DIR / f"{name}.csv"

        if not path.exists():

            report(
                "ERROR",
                "Missing split",
                str(path)
            )

            continue

        splits[name] = pd.read_csv(path)

    return splits


def canonical_paths(df):

    return {
        str((PROJECT_ROOT / p).resolve())
        for p in df["video_path"]
    }


# =====================================================
# 4. SPLIT OVERLAP
# =====================================================

def check_split_overlap(splits, prefix="Holdout"):

    for name, df in splits.items():

        duplicates = (
            len(df) - len(canonical_paths(df))
        )

        if duplicates:

            report(
                "ERROR",
                f"{prefix} internal duplicates",
                f"{name}: {duplicates}"
            )

    for first, second in combinations(splits, 2):

        paths_a = canonical_paths(splits[first])

        paths_b = canonical_paths(splits[second])

        overlap = paths_a.intersection(paths_b)

        if overlap:

            report(
                "ERROR",
                f"{prefix} split overlap",
                f"{first} vs {second}: "
                f"{len(overlap)} shared videos"
            )

        else:

            report(
                "PASS",
                f"{prefix} split overlap",
                f"{first} vs {second}: no overlap"
            )


# =====================================================
# 5. DATA INTEGRITY
# =====================================================

def check_data_integrity(splits):

    section("DATA INTEGRITY")

    all_data = pd.concat(
        splits.values(),
        ignore_index=True
    )

    missing_files = 0
    invalid_features = 0

    for _, row in all_data.iterrows():

        video_path = PROJECT_ROOT / row["video_path"]

        feature_path = (
            PROJECT_ROOT / row["processed_path"]
        )

        if not video_path.exists():

            missing_files += 1

            report(
                "ERROR",
                "Missing video",
                row["video_path"]
            )

        if not feature_path.exists():

            missing_files += 1

            report(
                "ERROR",
                "Missing feature file",
                row["processed_path"]
            )

            continue

        try:

            features = load_feature(
                row["processed_path"]
            )

            expected_shape = (
                SEQUENCE_LENGTH,
                FEATURE_DIM
            )

            if features.shape != expected_shape:

                invalid_features += 1

                report(
                    "ERROR",
                    "Invalid feature shape",
                    f"{feature_path.name}: "
                    f"{features.shape}"
                )

            elif not np.isfinite(features).all():

                invalid_features += 1

                report(
                    "ERROR",
                    "Invalid numerical values",
                    feature_path.name
                )

        except Exception as error:

            invalid_features += 1

            report(
                "ERROR",
                "Feature loading",
                str(error)
            )

    if missing_files == 0:

        report(
            "PASS",
            "File integrity",
            "All required files exist"
        )

    if invalid_features == 0 and missing_files == 0:

        report(
            "PASS",
            "Feature integrity",
            f"All feature arrays have shape "
            f"({SEQUENCE_LENGTH}, {FEATURE_DIM}) "
            f"and contain finite values"
        )

    manifest_path = (
        METADATA_DIR / "processed_manifest.csv"
    )

    if manifest_path.exists():

        manifest = pd.read_csv(manifest_path)

        expected = canonical_paths(manifest)

        observed = canonical_paths(all_data)

        missing = expected - observed
        unexpected = observed - expected

        report(
            "ERROR" if missing or unexpected else "PASS",
            "Manifest coverage",
            f"Missing: {len(missing)}, "
            f"Unexpected: {len(unexpected)}"
        )


# =====================================================
# 6. EXACT DUPLICATE DETECTION
# =====================================================

def build_hash_table(splits):

    records = []

    for split_name, df in splits.items():

        for _, row in df.iterrows():

            video_path = (
                PROJECT_ROOT / row["video_path"]
            )

            video_hash = None
            feature_hash = None

            if video_path.exists():

                try:
                    video_hash = hash_file(video_path)

                except OSError as error:

                    report(
                        "ERROR",
                        "Video hashing",
                        str(error)
                    )

            try:

                features = load_feature(
                    row["processed_path"]
                )

                feature_hash = hash_array(features)

            except Exception as error:

                report(
                    "ERROR",
                    "Feature hashing",
                    str(error)
                )

            records.append({
                "split": split_name,
                "video_path": row["video_path"],
                "class_id": int(row["class_id"]),
                "video_hash": video_hash,
                "feature_hash": feature_hash
            })

    return pd.DataFrame(records)


def check_duplicate_hashes(
    splits,
    prefix="Holdout"
):

    hashes = build_hash_table(splits)

    duplicates = []

    for column in ["video_hash", "feature_hash"]:

        cross_split_groups = 0

        valid = hashes.dropna(subset=[column])

        for digest, group in valid.groupby(column):

            if len(group) < 2:
                continue

            cross_split = (
                group["split"].nunique() > 1
            )

            conflicting_labels = (
                group["class_id"].nunique() > 1
            )

            if cross_split:
                cross_split_groups += 1

            for _, row in group.iterrows():

                duplicates.append({
                    "audit": prefix,
                    "hash_type": column,
                    "hash": digest,
                    "split": row["split"],
                    "video_path": row["video_path"],
                    "class_id": row["class_id"],
                    "cross_split": cross_split,
                    "conflicting_labels":
                        conflicting_labels
                })

            if conflicting_labels:

                report(
                    "ERROR",
                    f"{prefix} label conflict",
                    f"Identical {column} has "
                    f"different class labels"
                )

        complete = (
            hashes[column].notna().all()
        )

        level = (
            "ERROR" if cross_split_groups
            else "PASS" if complete
            else "WARN"
        )

        report(
            level,
            f"{prefix} {column}",
            f"{cross_split_groups} duplicate groups "
            f"across splits; "
            f"{hashes[column].isna().sum()} unchecked"
        )

    return duplicates


# =====================================================
# 7. NEAR-DUPLICATE DETECTION
# =====================================================

def check_near_duplicates(
    splits,
    threshold=0.995,
    prefix="Holdout"
):

    records = []

    vectors = []
    metadata = []

    for split_name, df in splits.items():

        for _, row in df.iterrows():

            try:

                features = load_feature(
                    row["processed_path"]
                )

                if features.shape != (
                    SEQUENCE_LENGTH,
                    FEATURE_DIM
                ):
                    continue

                if not np.isfinite(features).all():
                    continue

                # Coordinate and motion features only.
                # Exclude visibility and detection flags.
                vector = features[:, :308].flatten()

                norm = np.linalg.norm(vector)

                if norm < 1e-8:
                    continue

                vectors.append(vector / norm)

                metadata.append({
                    "split": split_name,
                    "video_path": row["video_path"],
                    "class_id": int(row["class_id"])
                })

            except Exception:
                continue

    if len(vectors) < 2:

        report(
            "WARN",
            "Near duplicates",
            "Insufficient valid features"
        )

        return records

    matrix = np.stack(vectors).astype(np.float32)

    # Block processing avoids allocating the complete
    # N x N similarity matrix at once.
    block_size = 256

    for start in range(0, len(matrix), block_size):

        end = min(start + block_size, len(matrix))

        similarities = matrix[start:end] @ matrix.T

        for local_index in range(end - start):

            i = start + local_index

            matches = np.flatnonzero(
                similarities[local_index] >= threshold
            )

            for j in matches:

                if j <= i:
                    continue

                first = metadata[i]
                second = metadata[j]

                if first["split"] == second["split"]:
                    continue

                records.append({
                    "audit": prefix,
                    "split_a": first["split"],
                    "split_b": second["split"],
                    "video_a": first["video_path"],
                    "video_b": second["video_path"],
                    "class_a": first["class_id"],
                    "class_b": second["class_id"],
                    "similarity": float(
                        np.clip(
                            similarities[local_index, j],
                            -1,
                            1
                        )
                    )
                })

    report(
        "WARN" if records else "INFO",
        f"{prefix} near duplicates",
        f"{len(records)} candidate pairs above "
        f"{threshold:.3f}; "
        f"{len(vectors)} samples examined"
    )

    return records


# =====================================================
# 8. SIGNER LEAKAGE
# =====================================================

def check_signer_overlap(
    splits,
    prefix="Holdout"
):

    possible_columns = [
        "signer_id",
        "subject_id",
        "participant_id",
        "person_id",
        "signer"
    ]

    signer_column = next(
        (
            column
            for column in possible_columns
            if all(
                column in df.columns
                for df in splits.values()
            )
        ),
        None
    )

    if signer_column is None:

        report(
            "WARN",
            f"{prefix} signer independence",
            "No signer metadata available. "
            "Signer independence cannot be verified."
        )

        return

    for first, second in combinations(splits, 2):

        series_a = splits[first][signer_column]

        series_b = splits[second][signer_column]

        signers_a = set(
            series_a.dropna().astype(str).str.strip()
        ) - {""}

        signers_b = set(
            series_b.dropna().astype(str).str.strip()
        ) - {""}

        overlap = signers_a.intersection(signers_b)

        missing = (
            series_a.isna().any()
            or series_b.isna().any()
            or series_a.astype(str).str.strip().eq("").any()
            or series_b.astype(str).str.strip().eq("").any()
        )

        if overlap:

            report(
                "WARN",
                f"{prefix} signer overlap",
                f"{first} vs {second}: "
                f"{len(overlap)} shared signers"
            )

        elif missing:

            report(
                "WARN",
                f"{prefix} signer overlap",
                "No known overlap, but signer IDs "
                "are incomplete"
            )

        else:

            report(
                "PASS",
                f"{prefix} signer overlap",
                f"{first} vs {second}: no shared IDs"
            )


# =====================================================
# 9. CLASS DISTRIBUTION
# =====================================================

def check_class_distribution(splits):

    section("CLASS DISTRIBUTION")

    distribution = pd.DataFrame({
        name: df["class_id"].value_counts()
        for name, df in splits.items()
    }).fillna(0).astype(int).sort_index()

    print(distribution)

    distribution.to_csv(
        OUTPUT_DIR / "class_distribution.csv"
    )

    for name in splits:

        counts = distribution[name]

        if (counts == 0).any():

            report(
                "WARN",
                "Missing classes",
                f"{name} does not contain all classes"
            )

        positive = counts[counts > 0]

        if len(positive):

            ratio = positive.max() / positive.min()

            report(
                "INFO",
                "Class imbalance",
                f"{name}: {ratio:.2f}"
            )

    distribution.plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.title("Class Distribution Across Splits")
    plt.xlabel("Class ID")
    plt.ylabel("Number of Videos")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_distribution.png",
        dpi=150
    )

    plt.close()


# =====================================================
# 10. CROSS-VALIDATION INTEGRITY
# =====================================================

def check_cross_validation(splits):

    section("CROSS-VALIDATION INTEGRITY")

    if not CV_DIR.exists():

        report(
            "WARN",
            "Cross-validation",
            "No CV directory found"
        )

        return []

    development = (
        canonical_paths(splits["train"])
        | canonical_paths(splits["val"])
    )

    test_paths = canonical_paths(splits["test"])

    validation_counter = Counter()

    duplicate_records = []

    completed_folds = 0

    for fold in range(1, 6):

        fold_dir = CV_DIR / f"fold_{fold}"

        train_path = fold_dir / "train.csv"

        val_path = fold_dir / "val.csv"

        if not train_path.exists() or not val_path.exists():

            report(
                "WARN",
                "Missing CV fold",
                f"Fold {fold}"
            )

            continue

        fold_train = pd.read_csv(train_path)

        fold_val = pd.read_csv(val_path)

        fold_splits = {
            "train": fold_train,
            "val": fold_val,
            "test": splits["test"]
        }

        train_paths = canonical_paths(fold_train)

        val_paths = canonical_paths(fold_val)

        completed_folds += 1

        validation_counter.update(val_paths)

        check_split_overlap(
            fold_splits,
            prefix=f"Fold {fold}"
        )

        if (train_paths | val_paths) != development:

            report(
                "ERROR",
                "CV development coverage",
                f"Fold {fold} has incorrect samples"
            )

        else:

            report(
                "PASS",
                "CV development coverage",
                f"Fold {fold}"
            )

        if (train_paths | val_paths) & test_paths:

            report(
                "ERROR",
                "CV test leakage",
                f"Fold {fold} contains test videos"
            )

        duplicate_records.extend(
            check_duplicate_hashes(
                fold_splits,
                prefix=f"Fold {fold}"
            )
        )

        check_signer_overlap(
            fold_splits,
            prefix=f"Fold {fold}"
        )

    invalid = [
        path for path in development
        if validation_counter[path] != 1
    ]

    unexpected = (
        set(validation_counter) - development
    )

    if completed_folds == 5:

        report(
            "ERROR" if invalid or unexpected else "PASS",
            "CV validation coverage",
            f"{len(invalid)} development samples "
            f"with incorrect validation frequency; "
            f"{len(unexpected)} unexpected samples"
        )

    else:

        report(
            "WARN",
            "CV completeness",
            f"Only {completed_folds}/5 folds available"
        )

    return duplicate_records


# =====================================================
# 11. OVERFITTING DETECTION
# =====================================================

def analyze_training_history(
    path,
    accuracy_gap_threshold=0.10,
    loss_ratio_threshold=1.5
):

    history = pd.read_csv(path)

    required = {
        "epoch",
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy"
    }

    if not required.issubset(history.columns):

        # Final retraining has no validation set.
        return None

    if history.empty:
        return None

    experiment = str(
        path.parent.relative_to(RESULTS_DIR)
    )

    # Lowest validation loss epoch.
    best_index = history["val_loss"].idxmin()

    best = history.loc[best_index]

    final = history.iloc[-1]

    if "val_macro_f1" in history.columns:

        selected = history.sort_values(
            ["val_macro_f1", "val_loss"],
            ascending=[False, True]
        ).iloc[0]

    else:

        selected = best

    accuracy_gap = float(
        final["train_accuracy"]
        - final["val_accuracy"]
    )

    selected_gap = float(
        selected["train_accuracy"]
        - selected["val_accuracy"]
    )

    loss_ratio = float(
        final["val_loss"]
        / max(float(best["val_loss"]), 1e-8)
    )

    loss_deterioration = (
        loss_ratio >= loss_ratio_threshold
        and final["train_loss"] < best["train_loss"]
        and final["epoch"] > best["epoch"]
    )

    suspected_overfitting = (
        accuracy_gap >= accuracy_gap_threshold
        or loss_deterioration
    )

    report(
        "WARN" if suspected_overfitting else "INFO",
        "Overfitting indicators",
        f"{experiment}: "
        f"final accuracy gap={accuracy_gap:.2%}, "
        f"validation loss ratio={loss_ratio:.2f}"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    axes[0].plot(
        history["epoch"],
        history["train_loss"],
        label="Training"
    )

    axes[0].plot(
        history["epoch"],
        history["val_loss"],
        label="Validation"
    )

    axes[0].axvline(
        selected["epoch"],
        linestyle="--",
        label="Selected epoch"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        history["epoch"],
        history["train_accuracy"],
        label="Training"
    )

    axes[1].plot(
        history["epoch"],
        history["val_accuracy"],
        label="Validation"
    )

    axes[1].axvline(
        selected["epoch"],
        linestyle="--"
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.suptitle(experiment)

    plt.tight_layout()

    filename = experiment.replace("/", "_").replace(
        "\\", "_"
    )

    plt.savefig(
        OUTPUT_DIR / f"{filename}_diagnostic.png",
        dpi=150
    )

    plt.close()

    return {
        "experiment": experiment,
        "total_epochs": len(history),
        "best_loss_epoch": int(best["epoch"]),
        "selected_epoch": int(selected["epoch"]),
        "selected_train_accuracy":
            float(selected["train_accuracy"]),
        "selected_val_accuracy":
            float(selected["val_accuracy"]),
        "selected_accuracy_gap": selected_gap,
        "final_train_accuracy":
            float(final["train_accuracy"]),
        "final_val_accuracy":
            float(final["val_accuracy"]),
        "final_accuracy_gap": accuracy_gap,
        "best_val_loss": float(best["val_loss"]),
        "final_val_loss": float(final["val_loss"]),
        "validation_loss_ratio": loss_ratio,
        "suspected_overfitting": bool(
            suspected_overfitting
        )
    }


def check_overfitting():

    section("OVERFITTING ANALYSIS")

    records = []

    for path in RESULTS_DIR.rglob("history.csv"):

        result = analyze_training_history(path)

        if result is not None:

            records.append(result)

    if records:

        df = pd.DataFrame(records)

        df.to_csv(
            OUTPUT_DIR / "overfitting_report.csv",
            index=False
        )

        print("\nTraining experiments analyzed:",
              len(df))

        print(
            "Experiments with warning indicators:",
            df["suspected_overfitting"].sum()
        )

    else:

        report(
            "WARN",
            "Training history",
            "No train-validation histories found"
        )

    return records


# =====================================================
# 12. EXTERNAL GENERALIZATION
# =====================================================

def check_generalization():

    section("EXTERNAL GENERALIZATION")

    final_path = (
        RESULTS_DIR
        / "final_model"
        / "evaluation_summary.json"
    )

    webcam_path = (
        RESULTS_DIR
        / "webcam_debug"
        / "isolated_predictions.csv"
    )

    if not final_path.exists() or not webcam_path.exists():

        report(
            "INFO",
            "External generalization",
            "Offline or webcam results unavailable"
        )

        return

    with open(final_path, encoding="utf-8") as file:

        offline = json.load(file)

    webcam = pd.read_csv(webcam_path)

    if webcam.empty:
        return

    offline_accuracy = float(
        offline["test_accuracy"]
    )

    correct = (
        webcam["expected"].astype(str).str.lower()
        == webcam["predicted"].astype(str).str.lower()
    )

    webcam_accuracy = float(correct.mean())

    gap = offline_accuracy - webcam_accuracy

    wrong = webcam.loc[~correct]

    high_confidence_errors = int(
        (wrong["confidence"] >= 0.90).sum()
    )

    report(
        "WARN" if gap >= 0.20 else "INFO",
        "External generalization gap",
        f"Offline={offline_accuracy:.2%}, "
        f"Webcam={webcam_accuracy:.2%}, "
        f"Gap={gap:.2%}"
    )

    report(
        "INFO",
        "High confidence errors",
        f"{high_confidence_errors}/{len(wrong)} "
        f"incorrect predictions had confidence >= 90%"
    )

    confusion = pd.crosstab(
        webcam["expected"],
        webcam["predicted"]
    )

    confusion.to_csv(
        OUTPUT_DIR / "webcam_confusion_matrix.csv"
    )

    detection_columns = [
        "pose_detection",
        "face_detection",
        "left_hand_detection",
        "right_hand_detection"
    ]

    available = [
        c for c in detection_columns
        if c in webcam.columns
    ]

    if available:

        detection = webcam.groupby(
            "expected"
        )[available].mean()

        detection.to_csv(
            OUTPUT_DIR / "webcam_detection_rates.csv"
        )

    summary = {
        "offline_accuracy": offline_accuracy,
        "webcam_accuracy": webcam_accuracy,
        "webcam_attempts": len(webcam),
        "generalization_gap": gap,
        "high_confidence_errors":
            high_confidence_errors,
        "incorrect_predictions": len(wrong),
        "prediction_distribution":
            webcam["predicted"].value_counts().to_dict()
    }

    with open(
        OUTPUT_DIR / "generalization_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)




def check_grouped_cv():

    section("RECORDING GROUP CROSS-VALIDATION")

    grouped_dir = RESULTS_DIR / "grouped_cv"

    manifest_path = (
        METADATA_DIR / "grouped_manifest.csv"
    )

    if not manifest_path.exists():

        report(
            "INFO",
            "Grouped CV",
            "Grouped manifest not available"
        )

        return

    manifest = pd.read_csv(manifest_path)

    expected_paths = canonical_paths(manifest)

    expected_classes = set(manifest["class_id"])

    group_lookup = {
        str((PROJECT_ROOT / row["video_path"]).resolve()):
            row["recording_group"]
        for _, row in manifest.iterrows()
    }

    validation_counter = Counter()

    completed_folds = 0

    duplicate_records = []
    near_duplicate_records = []

    for fold in range(1, 3):

        fold_dir = grouped_dir / f"fold_{fold}"

        train_path = fold_dir / "train.csv"
        val_path = fold_dir / "val.csv"

        if not train_path.exists() or not val_path.exists():

            report(
                "ERROR",
                "Grouped CV",
                f"Missing fold {fold}"
            )

            continue

        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)

        fold_splits = {
            "train": train_df,
            "val": val_df
        }

        prefix = f"Grouped fold {fold}"

        check_split_overlap(
            fold_splits,
            prefix=prefix
        )

        train_groups = set(
            train_df["recording_group"]
        )

        val_groups = set(
            val_df["recording_group"]
        )

        overlap = train_groups & val_groups

        report(
            "ERROR" if overlap else "PASS",
            f"{prefix} group overlap",
            f"Shared groups: {sorted(overlap)}"
        )

        train_videos = canonical_paths(train_df)
        val_videos = canonical_paths(val_df)

        coverage_valid = (
            train_videos | val_videos
        ) == expected_paths

        report(
            "PASS" if coverage_valid else "ERROR",
            f"{prefix} dataset coverage",
            f"Training: {len(train_df)}, "
            f"Validation: {len(val_df)}"
        )

        class_coverage = (
            set(train_df["class_id"]) == expected_classes
            and
            set(val_df["class_id"]) == expected_classes
        )

        report(
            "PASS" if class_coverage else "ERROR",
            f"{prefix} class coverage",
            "All classes present"
            if class_coverage
            else "Missing classes detected"
        )

        # Verify group assignments against the manifest.

        mismatches = 0

        for df in fold_splits.values():

            for _, row in df.iterrows():

                path = str(
                    (PROJECT_ROOT / row["video_path"])
                    .resolve()
                )

                if group_lookup.get(path) != row["recording_group"]:

                    mismatches += 1

        report(
            "ERROR" if mismatches else "PASS",
            f"{prefix} group assignment",
            f"Mismatches: {mismatches}"
        )

        duplicate_records.extend(
            check_duplicate_hashes(
                fold_splits,
                prefix=prefix
            )
        )

        near_duplicate_records.extend(
            check_near_duplicates(
                fold_splits,
                prefix=prefix
            )
        )

        validation_counter.update(val_videos)

        completed_folds += 1

    invalid = [
        path for path in expected_paths
        if validation_counter[path] != 1
    ]

    unexpected = (
        set(validation_counter) - expected_paths
    )

    valid = (
        completed_folds == 2
        and not invalid
        and not unexpected
    )

    report(
        "PASS" if valid else "ERROR",
        "Grouped CV validation coverage",
        f"Completed folds: {completed_folds}/2, "
        f"Invalid samples: {len(invalid)}, "
        f"Unexpected samples: {len(unexpected)}"
    )

    pd.DataFrame(
        duplicate_records,
        columns=[
            "audit", "hash_type", "hash",
            "split", "video_path", "class_id",
            "cross_split", "conflicting_labels"
        ]
    ).to_csv(
        OUTPUT_DIR / "grouped_exact_duplicates.csv",
        index=False
    )

    pd.DataFrame(
        near_duplicate_records,
        columns=[
            "audit", "split_a", "split_b",
            "video_a", "video_b",
            "class_a", "class_b", "similarity"
        ]
    ).to_csv(
        OUTPUT_DIR / "grouped_near_duplicates.csv",
        index=False
    )

    report(
        "WARN",
        "Signer independence",
        "Recording groups are provisional. "
        "Actual signer independence is unverified."
    )



# =====================================================
# 13. MAIN DIAGNOSTIC PIPELINE
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["all", "data", "training"],
        default="all"
    )

    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.995
    )

    parser.add_argument(
        "--strict",
        action="store_true"
    )

    args = parser.parse_args()

    if not 0 < args.similarity_threshold <= 1:

        raise ValueError(
            "Similarity threshold must be in (0, 1]."
        )

    section("SIGN LANGUAGE ML DIAGNOSTICS")

    if args.mode in ["all", "data"]:

        check_grouped_cv()

    if args.mode in ["all", "data"]:

        splits = load_splits()

        if len(splits) == 3:

            check_split_overlap(splits)

            check_data_integrity(splits)

            section("EXACT DUPLICATE DETECTION")

            duplicates = check_duplicate_hashes(
                splits
            )

            section("NEAR-DUPLICATE DETECTION")

            near_duplicates = check_near_duplicates(
                splits,
                threshold=args.similarity_threshold
            )

            section("SIGNER INDEPENDENCE")

            check_signer_overlap(splits)

            check_class_distribution(splits)

            duplicates.extend(
                check_cross_validation(splits)
            )

            pd.DataFrame(
                duplicates,
                columns=[
                    "audit", "hash_type", "hash",
                    "split", "video_path", "class_id",
                    "cross_split", "conflicting_labels"
                ]
            ).to_csv(
                OUTPUT_DIR / "exact_duplicates.csv",
                index=False
            )

            pd.DataFrame(
                near_duplicates,
                columns=[
                    "audit", "split_a", "split_b",
                    "video_a", "video_b",
                    "class_a", "class_b", "similarity"
                ]
            ).to_csv(
                OUTPUT_DIR / "near_duplicates.csv",
                index=False
            )

    if args.mode in ["all", "training"]:

        check_overfitting()

        check_generalization()

    counts = Counter(
        finding["level"]
        for finding in FINDINGS
    )

    summary = {
        "mode": args.mode,
        "passes": counts["PASS"],
        "warnings": counts["WARN"],
        "errors": counts["ERROR"],
        "information": counts["INFO"],
        "findings": FINDINGS
    }

    with open(
        OUTPUT_DIR / "diagnostic_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    pd.DataFrame(FINDINGS).to_csv(
        OUTPUT_DIR / "diagnostic_findings.csv",
        index=False
    )

    section("FINAL DIAGNOSTIC SUMMARY")

    print(f"Passed checks: {counts['PASS']}")
    print(f"Warnings: {counts['WARN']}")
    print(f"Errors: {counts['ERROR']}")
    print(f"Informational: {counts['INFO']}")

    if counts["ERROR"]:

        print(
            "\nCritical data integrity or leakage "
            "issues require investigation."
        )

    elif counts["WARN"]:

        print(
            "\nNo critical errors detected by the "
            "completed checks. Review all warnings."
        )

    else:

        print(
            "\nNo issues flagged by the completed "
            "checks. This is not proof of "
            "leakage-free generalization."
        )

    print(f"\nReports saved to: {OUTPUT_DIR}")

    if args.strict and counts["ERROR"]:

        raise SystemExit(1)


if __name__ == "__main__":
    main()
