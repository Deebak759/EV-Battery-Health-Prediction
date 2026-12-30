
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "nasa"
    / "model_evaluation"
    / "NASA_grouped_model_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "nasa"
    / "model_evaluation"
    / "plots"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

TARGETS = ["SOH_Initial", "SOH_Nominal"]

MODELS = [
    "Linear Regression",
    "Random Forest",
    "Extra Trees",
    "Gradient Boosting"
]

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("NASA ACTUAL VS PREDICTED SOH VISUALISATION")
    print("=" * 75)

    df = pd.read_csv(INPUT_FILE)

    required = [
        "Target",
        "Battery_ID",
        "Cycle_Number",
        "Model",
        "Actual_SOH",
        "Predicted_SOH"
    ]

    if df[required].isnull().any().any():
        raise ValueError("Missing values found in prediction data.")

    generated = 0

    # ========================================================
    # 1. INDIVIDUAL BATTERY PLOTS
    # ========================================================

    print("\nGenerating individual battery plots...")

    for target in TARGETS:

        target_dir = OUTPUT_DIR / target
        target_dir.mkdir(parents=True, exist_ok=True)

        for battery in BATTERIES:

            battery_df = df[
                (df["Target"] == target)
                & (df["Battery_ID"] == battery)
            ]

            if battery_df.empty:
                raise ValueError(
                    f"No data for {target}, {battery}"
                )

            actual_data = (
                battery_df[
                    ["Cycle_Number", "Actual_SOH"]
                ]
                .drop_duplicates()
                .sort_values("Cycle_Number")
            )

            fig, axes = plt.subplots(
                2, 2,
                figsize=(15, 10),
                sharex=True,
                sharey=True
            )

            axes = axes.flatten()

            for ax, model_name in zip(axes, MODELS):

                model_df = battery_df[
                    battery_df["Model"] == model_name
                ].sort_values("Cycle_Number")

                if model_df.empty:
                    raise ValueError(
                        f"Missing model predictions: {model_name}"
                    )

                ax.plot(
                    actual_data["Cycle_Number"],
                    actual_data["Actual_SOH"],
                    label="Actual SOH",
                    linewidth=2
                )

                ax.plot(
                    model_df["Cycle_Number"],
                    model_df["Predicted_SOH"],
                    label="Predicted SOH",
                    linewidth=1.5,
                    linestyle="--"
                )

                mae = (
                    model_df["Actual_SOH"]
                    - model_df["Predicted_SOH"]
                ).abs().mean()

                ax.set_title(
                    f"{model_name}\nMAE = {mae:.3f}%"
                )

                ax.set_xlabel("Cycle Number")
                ax.set_ylabel("SOH (%)")

                ax.grid(True, alpha=0.3)
                ax.legend()

            fig.suptitle(
                f"{target} - {battery}: Actual vs Predicted SOH",
                fontsize=15
            )

            fig.tight_layout()

            filename = (
                f"{target}_{battery}_prediction_comparison.png"
            )

            fig.savefig(
                target_dir / filename,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

            generated += 1

            print(f"Saved: {target_dir / filename}")


    # ========================================================
    # 2. BEST MODEL PER TARGET, ALL BATTERIES
    # ========================================================

    print("\nGenerating best-model comparison plots...")

    best_models = {
        "SOH_Initial": "Linear Regression",
        "SOH_Nominal": "Gradient Boosting"
    }

    for target, best_model in best_models.items():

        fig, axes = plt.subplots(
            2, 2,
            figsize=(15, 10),
            sharey=True
        )

        axes = axes.flatten()

        for ax, battery in zip(axes, BATTERIES):

            subset = df[
                (df["Target"] == target)
                & (df["Battery_ID"] == battery)
                & (df["Model"] == best_model)
            ].sort_values("Cycle_Number")

            if subset.empty:
                raise ValueError(
                    f"Missing data for {target}, {battery}"
                )

            ax.plot(
                subset["Cycle_Number"],
                subset["Actual_SOH"],
                label="Actual SOH",
                linewidth=2
            )

            ax.plot(
                subset["Cycle_Number"],
                subset["Predicted_SOH"],
                label="Predicted SOH",
                linewidth=1.5,
                linestyle="--"
            )

            mae = (
                subset["Actual_SOH"]
                - subset["Predicted_SOH"]
            ).abs().mean()

            ax.set_title(
                f"{battery} | MAE = {mae:.3f}%"
            )

            ax.set_xlabel("Cycle Number")
            ax.set_ylabel("SOH (%)")

            ax.grid(True, alpha=0.3)
            ax.legend()

        fig.suptitle(
            f"{target} - Best Model: {best_model}",
            fontsize=15
        )

        fig.tight_layout()

        filename = (
            f"{target}_best_model_all_batteries.png"
        )

        fig.savefig(
            OUTPUT_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        generated += 1

        print(f"Saved: {OUTPUT_DIR / filename}")


    # ========================================================
    # 3. SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("NASA PREDICTION VISUALISATION COMPLETED")
    print("=" * 75)

    print(f"\nTotal plots generated: {generated}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
