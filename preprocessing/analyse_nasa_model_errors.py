
from pathlib import Path

import numpy as np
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
    / "error_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def main():

    print("=" * 75)
    print("NASA GROUPED MODEL ERROR ANALYSIS")
    print("=" * 75)

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Target",
        "Battery_ID",
        "Model",
        "Actual_SOH",
        "Predicted_SOH",
        "Residual",
        "Absolute_Error"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values detected.")

    print(f"\nTotal prediction records: {len(df)}")
    print(f"Batteries: {df['Battery_ID'].nunique()}")
    print(f"Models: {df['Model'].nunique()}")


    # ========================================================
    # 1. BATTERY-WISE ERROR METRICS
    # ========================================================

    print("\n" + "=" * 75)
    print("1. BATTERY-WISE MODEL PERFORMANCE")
    print("=" * 75)

    battery_results = []

    for (target, battery, model), group in df.groupby(
        ["Target", "Battery_ID", "Model"]
    ):

        actual = group["Actual_SOH"]
        predicted = group["Predicted_SOH"]

        residual = actual - predicted

        mae = np.mean(np.abs(residual))
        rmse = np.sqrt(np.mean(residual ** 2))
        bias = np.mean(predicted - actual)
        max_error = np.max(np.abs(residual))

        battery_results.append({
            "Target": target,
            "Battery_ID": battery,
            "Model": model,
            "Records": len(group),
            "MAE": mae,
            "RMSE": rmse,
            "Bias": bias,
            "Max_Absolute_Error": max_error
        })

    battery_df = pd.DataFrame(battery_results)

    print(
        battery_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    battery_df.to_csv(
        OUTPUT_DIR / "NASA_battery_wise_metrics.csv",
        index=False
    )


    # ========================================================
    # 2. OVERALL BIAS ANALYSIS
    # ========================================================

    print("\n" + "=" * 75)
    print("2. MODEL BIAS ANALYSIS")
    print("=" * 75)

    bias_results = []

    for (target, model), group in df.groupby(
        ["Target", "Model"]
    ):

        bias = np.mean(
            group["Predicted_SOH"] - group["Actual_SOH"]
        )

        over_predictions = (
            group["Predicted_SOH"] > group["Actual_SOH"]
        ).sum()

        under_predictions = (
            group["Predicted_SOH"] < group["Actual_SOH"]
        ).sum()

        bias_results.append({
            "Target": target,
            "Model": model,
            "Mean_Bias": bias,
            "Overpredictions": over_predictions,
            "Underpredictions": under_predictions,
            "Total_Records": len(group)
        })

    bias_df = pd.DataFrame(bias_results)

    print(
        bias_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    bias_df.to_csv(
        OUTPUT_DIR / "NASA_model_bias_analysis.csv",
        index=False
    )


    # ========================================================
    # 3. ERROR DISTRIBUTION
    # ========================================================

    print("\n" + "=" * 75)
    print("3. ABSOLUTE ERROR DISTRIBUTION")
    print("=" * 75)

    thresholds = [2, 5, 10]

    distribution_results = []

    for (target, model), group in df.groupby(
        ["Target", "Model"]
    ):

        errors = group["Absolute_Error"]

        result = {
            "Target": target,
            "Model": model,
            "Mean_Error": errors.mean(),
            "Median_Error": errors.median(),
            "Maximum_Error": errors.max()
        }

        for threshold in thresholds:

            result[f"Within_{threshold}_Percent"] = (
                errors <= threshold
            ).sum()

            result[f"Within_{threshold}_Percent_Rate"] = (
                errors <= threshold
            ).mean() * 100

        distribution_results.append(result)

    distribution_df = pd.DataFrame(distribution_results)

    print(
        distribution_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    distribution_df.to_csv(
        OUTPUT_DIR / "NASA_error_distribution.csv",
        index=False
    )


    # ========================================================
    # 4. HIGH-ERROR RECORDS
    # ========================================================

    print("\n" + "=" * 75)
    print("4. HIGH-ERROR RECORDS (ABSOLUTE ERROR > 10%)")
    print("=" * 75)

    high_errors = df[
        df["Absolute_Error"] > 10
    ].copy()

    high_errors = high_errors.sort_values(
        "Absolute_Error",
        ascending=False
    )

    print(f"\nHigh-error records: {len(high_errors)}")

    if len(high_errors) > 0:

        print(
            high_errors[
                [
                    "Target",
                    "Battery_ID",
                    "Cycle_Number",
                    "Model",
                    "Actual_SOH",
                    "Predicted_SOH",
                    "Residual",
                    "Absolute_Error"
                ]
            ].head(30).to_string(index=False)
        )

    high_errors.to_csv(
        OUTPUT_DIR / "NASA_high_error_records.csv",
        index=False
    )


    # ========================================================
    # 5. BEST MODEL PER BATTERY
    # ========================================================

    print("\n" + "=" * 75)
    print("5. BEST MODEL FOR EACH BATTERY AND TARGET")
    print("=" * 75)

    best_battery_models = (
        battery_df.sort_values("MAE")
        .groupby(
            ["Target", "Battery_ID"],
            as_index=False
        )
        .first()
    )

    print(
        best_battery_models.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    best_battery_models.to_csv(
        OUTPUT_DIR / "NASA_best_model_per_battery.csv",
        index=False
    )


    # ========================================================
    # 6. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("NASA ERROR ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nOutput folder: {OUTPUT_DIR}")

    print("\nGenerated files:")
    print("- NASA_battery_wise_metrics.csv")
    print("- NASA_model_bias_analysis.csv")
    print("- NASA_error_distribution.csv")
    print("- NASA_high_error_records.csv")
    print("- NASA_best_model_per_battery.csv")


if __name__ == "__main__":
    main()
