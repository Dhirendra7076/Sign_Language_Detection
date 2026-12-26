
from pathlib import Path

import argparse
import json
import subprocess
import sys
import time

import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_SCRIPT = (

    PROJECT_ROOT

    / "src"

    / "cross_validate_v2.py"

)

RESULTS_DIR = (

    PROJECT_ROOT

    / "results"

    / "grouped_cv_v2"

)

OUTPUT_DIR = (

    PROJECT_ROOT

    / "results"

    / "ablation"

)

BASELINE_PATH = (

    PROJECT_ROOT

    / "results"

    / "grouped_cv"

    / "bilstm_attention"

    / "grouped_cv_summary.json"

)


# =====================================================
# 1. EXPERIMENT CONFIGURATIONS
# =====================================================

EXPERIMENTS = [

    {
        "name": "control_no_aug",
        "features": "v1",
        "augmentation": "none"
    },

    {
        "name": "control_basic_aug",
        "features": "v1",
        "augmentation": "basic"
    },

    {
        "name": "v2_a",
        "features": "v2_a",
        "augmentation": "basic"
    },

    {
        "name": "v2_b",
        "features": "v2_b",
        "augmentation": "basic"
    },

    {
        "name": "v2_c",
        "features": "v2_c",
        "augmentation": "basic"
    },

    {
        "name": "v2_d",
        "features": "v2_c",
        "augmentation": "dropout"
    },

    {
        "name": "v2_e",
        "features": "v2_c",
        "augmentation": "full"
    }

]


# =====================================================
# 2. EXECUTE ONE EXPERIMENT
# =====================================================

def run_experiment(experiment, args):

    name = experiment["name"]

    summary_path = (

        RESULTS_DIR

        / name

        / "grouped_cv_summary.json"

    )

    if args.resume and summary_path.exists():

        with open(

            summary_path,

            "r",

            encoding="utf-8"

        ) as file:

            summary = json.load(file)

        if (

            summary["feature_config"]

            != experiment["features"]

            or summary["augmentation"]

            != experiment["augmentation"]

        ):

            raise ValueError(
                f"Existing configuration mismatch: {name}"
            )

        for fold in [1, 2]:

            fold_dir = (
                RESULTS_DIR / name / f"fold_{fold}"
            )

            history = pd.read_csv(
                fold_dir / "history.csv"
            )

            if len(history) > args.epochs:

                raise ValueError(
                    f"Epoch budget mismatch: {name}"
                )

            checkpoint = (

                PROJECT_ROOT

                / "checkpoints"

                / "grouped_cv_v2"

                / name

                / f"fold_{fold}_best.pt"

            )

            if not checkpoint.exists():

                raise FileNotFoundError(checkpoint)

        print(f"\n[SKIP] Completed experiment: {name}")

        return summary

    command = [

        sys.executable,

        "-u",

        str(TRAIN_SCRIPT),

        "--experiment",

        name,

        "--model",

        "bilstm_attention",

        "--feature-config",

        experiment["features"],

        "--augmentation",

        experiment["augmentation"],

        "--epochs",

        str(args.epochs),

        "--batch-size",

        str(args.batch_size),

        "--patience",

        str(args.patience)

    ]

    print("\n" + "#" * 70)

    print("STARTING EXPERIMENT:", name)

    print("#" * 70)

    subprocess.run(

        command,

        cwd=PROJECT_ROOT,

        check=True

    )

    with open(

        summary_path,

        "r",

        encoding="utf-8"

    ) as file:

        return json.load(file)


# =====================================================
# 3. LOAD ORIGINAL BASELINE
# =====================================================

def load_baseline():

    with open(

        BASELINE_PATH,

        "r",

        encoding="utf-8"

    ) as file:

        baseline = json.load(file)

    baseline["experiment"] = "original_v1"

    baseline["feature_config"] = "v1"

    baseline["feature_dim"] = 327

    baseline["augmentation"] = "original"

    baseline["parameters"] = 196617

    return baseline


# =====================================================
# 4. GENERATE COMPARISON REPORT
# =====================================================

def generate_comparison(summaries):

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    comparison = pd.DataFrame(
        summaries
    )

    baseline = comparison.loc[

        comparison["experiment"] == "original_v1"

    ].iloc[0]

    comparison["accuracy_gain_pp"] = (

        comparison["pooled_accuracy"]

        - baseline["pooled_accuracy"]

    ) * 100

    comparison["macro_f1_gain_pp"] = (

        comparison["pooled_macro_f1"]

        - baseline["pooled_macro_f1"]

    ) * 100

    comparison["incremental_f1_gain_pp"] = (

        comparison["pooled_macro_f1"].diff()

        * 100

    )

    # Original V1 is a historical reference,
    # not part of the cumulative ablation chain.

    comparison.loc[

        comparison["experiment"].isin(
            ["original_v1", "control_no_aug"]
        ),

        "incremental_f1_gain_pp"

    ] = float("nan")

    comparison.to_csv(

        OUTPUT_DIR / "ablation_comparison.csv",

        index=False

    )

    ranking = comparison.sort_values(

        ["pooled_macro_f1", "pooled_accuracy"],

        ascending=False

    )

    ranking.to_csv(

        OUTPUT_DIR / "ablation_ranking.csv",

        index=False

    )

    return comparison, ranking


# =====================================================
# 5. PLOT EXPERIMENT RESULTS
# =====================================================

def plot_comparison(comparison):

    metrics = [

        (
            "pooled_accuracy",
            "Pooled Accuracy",
            "accuracy_comparison.png"
        ),

        (
            "pooled_macro_f1",
            "Pooled Macro F1",
            "macro_f1_comparison.png"
        ),

        (
            "macro_f1_gain_pp",
            "Macro F1 Gain (Percentage Points)",
            "f1_improvement.png"
        )

    ]

    for column, title, filename in metrics:

        values = comparison[column]

        if column != "macro_f1_gain_pp":

            values = values * 100

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        bars = ax.bar(

            comparison["experiment"],

            values

        )

        ax.bar_label(

            bars,

            fmt="%.2f",

            padding=3

        )

        ax.set_title(title)

        ax.set_ylabel(

            "Percentage points"

            if column == "macro_f1_gain_pp"

            else "Percent"

        )

        if column == "macro_f1_gain_pp":

            ax.axhline(
                0,
                color="black",
                linewidth=1
            )

        else:

            ax.set_ylim(0, 110)

        ax.tick_params(

            axis="x",

            labelrotation=35

        )

        ax.grid(

            axis="y",

            alpha=0.25

        )

        plt.tight_layout()

        plt.savefig(

            OUTPUT_DIR / filename,

            dpi=150

        )

        plt.close(fig)


# =====================================================
# 6. PER-CLASS COMPARISON
# =====================================================

def compare_classes():

    frames = []

    baseline_path = (

        BASELINE_PATH.parent

        / "class_accuracy.csv"

    )

    baseline = pd.read_csv(
        baseline_path
    )

    baseline["experiment"] = "original_v1"

    frames.append(baseline)

    for experiment in EXPERIMENTS:

        path = (

            RESULTS_DIR

            / experiment["name"]

            / "class_accuracy.csv"

        )

        df = pd.read_csv(path)

        df["experiment"] = experiment["name"]

        frames.append(df)

    combined = pd.concat(

        frames,

        ignore_index=True

    )

    comparison = combined.pivot(

        index="label",

        columns="experiment",

        values="accuracy"

    )

    ordered_columns = [

        "original_v1"

    ] + [

        experiment["name"]

        for experiment in EXPERIMENTS

    ]

    comparison = comparison[
        ordered_columns
    ]

    comparison.to_csv(

        OUTPUT_DIR / "per_class_comparison.csv"

    )

    fig, ax = plt.subplots(

        figsize=(13, 7)

    )

    image = ax.imshow(

        comparison.to_numpy(),

        cmap="Blues",

        vmin=0,

        vmax=1,

        aspect="auto"

    )

    ax.set_xticks(

        range(len(comparison.columns)),

        comparison.columns,

        rotation=40,

        ha="right"

    )

    ax.set_yticks(

        range(len(comparison.index)),

        comparison.index

    )

    for row in range(len(comparison.index)):

        for col in range(len(comparison.columns)):

            value = comparison.iloc[row, col]

            ax.text(

                col,

                row,

                f"{value * 100:.1f}%",

                ha="center",

                va="center",

                color=(

                    "white"

                    if value > 0.6

                    else "black"

                )

            )

    fig.colorbar(
        image,
        ax=ax
    )

    ax.set_title(
        "Per-Class Recall Across Experiments"
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "per_class_comparison.png",

        dpi=150

    )

    plt.close(fig)


# =====================================================
# 7. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--epochs",

        type=int,

        default=100

    )

    parser.add_argument(

        "--batch-size",

        type=int,

        default=16

    )

    parser.add_argument(

        "--patience",

        type=int,

        default=15

    )

    parser.add_argument(

        "--resume",

        action="store_true"

    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    run_config = {

        "epochs": args.epochs,

        "batch_size": args.batch_size,

        "patience": args.patience

    }

    config_path = OUTPUT_DIR / "run_config.json"

    if args.resume:

        if not config_path.exists():

            raise FileNotFoundError(
                "No saved ablation run configuration."
            )

        with open(config_path, "r") as file:

            previous_config = json.load(file)

        if previous_config != run_config:

            raise ValueError(
                "Resume settings differ from original run."
            )

    else:

        with open(config_path, "w") as file:

            json.dump(
                run_config,
                file,
                indent=4
            )

    start_time = time.perf_counter()

    summaries = [
        load_baseline()
    ]

    for index, experiment in enumerate(

        EXPERIMENTS,

        start=1

    ):

        print(

            f"\nEXPERIMENT {index}/{len(EXPERIMENTS)}"

        )

        summary = run_experiment(

            experiment,

            args

        )

        summaries.append(summary)

        # Save progress after every experiment.

        pd.DataFrame(summaries).to_csv(

            OUTPUT_DIR / "ablation_progress.csv",

            index=False

        )

    comparison, ranking = generate_comparison(

        summaries

    )

    plot_comparison(comparison)

    compare_classes()

    best = ranking.iloc[0]

    best_result = {

        "experiment": str(best["experiment"]),

        "feature_config": str(best["feature_config"]),

        "augmentation": str(best["augmentation"]),

        "feature_dim": int(best["feature_dim"]),

        "pooled_accuracy": float(
            best["pooled_accuracy"]
        ),

        "pooled_macro_f1": float(
            best["pooled_macro_f1"]
        ),

        "accuracy_gain_pp": float(
            best["accuracy_gain_pp"]
        ),

        "macro_f1_gain_pp": float(
            best["macro_f1_gain_pp"]
        )

    }

    with open(

        OUTPUT_DIR / "best_experiment.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            best_result,

            file,

            indent=4

        )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 80)

    print("FINAL ABLATION STUDY RESULTS")

    print("=" * 80)

    columns = [

        "experiment",

        "feature_dim",

        "augmentation",

        "pooled_accuracy",

        "pooled_macro_f1",

        "accuracy_gain_pp",

        "macro_f1_gain_pp"

    ]

    print(

        ranking[columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.4f}"

        )

    )

    print("\nBEST EXPERIMENT")

    print(json.dumps(best_result, indent=4))

    print(

        f"\nElapsed time: {elapsed / 60:.2f} minutes"

    )


if __name__ == "__main__":

    main()
