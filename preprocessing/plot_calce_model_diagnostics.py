
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


INPUT_FILE = Path(
    "outputs/calce/model_diagnostics/"
    "CALCE_best_model_predictions.csv"
)

OUTPUT_DIR = Path("outputs/calce/model_diagnostics/plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

TARGETS = ["SOH_Initial", "SOH_Rated"]

BATTERIES = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


print("========== CALCE MODEL DIAGNOSTIC PLOTS ==========")

for target in TARGETS:

    data = df[df["Target"] == target].copy()

    print(f"\nGenerating plots for {target}...")

    # 1. Actual versus predicted SOH
    plt.figure(figsize=(8, 7))

    plt.scatter(
        data["Actual_SOH"],
        data["Predicted_SOH"],
        alpha=0.35,
        s=18,
        label="Predictions",
    )

    minimum = min(
        data["Actual_SOH"].min(),
        data["Predicted_SOH"].min(),
    )

    maximum = max(
        data["Actual_SOH"].max(),
        data["Predicted_SOH"].max(),
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        linewidth=2,
        label="Perfect prediction",
    )

    plt.xlabel("Actual SOH (%)")
    plt.ylabel("Predicted SOH (%)")
    plt.title(f"{target}: Actual vs Predicted")
    plt.legend()
    plt.grid(alpha=0.25)

    save_plot(f"{target}_actual_vs_predicted.png")

    # 2. Residual distribution
    plt.figure(figsize=(8, 6))

    plt.hist(
        data["Residual"],
        bins=40,
        edgecolor="black",
        alpha=0.8,
    )

    plt.axvline(0, linestyle="--", linewidth=2)

    plt.xlabel("Residual (Actual - Predicted) (%)")
    plt.ylabel("Frequency")
    plt.title(f"{target}: Residual Distribution")
    plt.grid(alpha=0.25)

    save_plot(f"{target}_residual_distribution.png")

    # 3. Residuals versus actual SOH
    plt.figure(figsize=(8, 6))

    plt.scatter(
        data["Actual_SOH"],
        data["Residual"],
        alpha=0.35,
        s=18,
    )

    plt.axhline(0, linestyle="--", linewidth=2)

    plt.xlabel("Actual SOH (%)")
    plt.ylabel("Residual (Actual - Predicted) (%)")
    plt.title(f"{target}: Residuals vs Actual SOH")
    plt.grid(alpha=0.25)

    save_plot(f"{target}_residuals_vs_actual.png")

    # 4. Actual and predicted SOH across cycle number,
    # separated by held-out battery.
    for battery in BATTERIES:

        battery_data = data[
            data["Battery_ID"] == battery
        ].sort_values("Global_Cycle")

        plt.figure(figsize=(11, 6))

        plt.plot(
            battery_data["Global_Cycle"],
            battery_data["Actual_SOH"],
            label="Actual SOH",
            linewidth=2,
        )

        plt.plot(
            battery_data["Global_Cycle"],
            battery_data["Predicted_SOH"],
            label="Predicted SOH",
            linewidth=1.5,
            alpha=0.85,
        )

        plt.xlabel("Global Cycle")
        plt.ylabel("SOH (%)")
        plt.title(f"{target}: {battery} Actual vs Predicted")
        plt.legend()
        plt.grid(alpha=0.25)

        save_plot(
            f"{target}_{battery}_cycle_predictions.png"
        )

    # 5. Absolute error by battery
    battery_mae = (
        data.groupby("Battery_ID")["Absolute_Error"]
        .mean()
        .reindex(BATTERIES)
    )

    plt.figure(figsize=(8, 6))

    plt.bar(
        battery_mae.index,
        battery_mae.values,
    )

    plt.ylabel("Mean Absolute Error (percentage points)")
    plt.xlabel("Held-out Battery")
    plt.title(f"{target}: Battery-wise MAE")
    plt.grid(axis="y", alpha=0.25)

    save_plot(f"{target}_battery_wise_MAE.png")


print("\n========== PLOT GENERATION COMPLETED ==========")
print(f"Plots saved in: {OUTPUT_DIR}")

for plot_file in sorted(OUTPUT_DIR.glob("*.png")):
    print(plot_file.name)
