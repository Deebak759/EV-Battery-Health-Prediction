opened

from pathlib import Path

import json
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VALIDATION_DIR = (
    PROJECT_ROOT / "outputs" / "nasa" / "grouped_validation"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "nasa" / "model_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = ["SOH_Initial", "SOH_Nominal"]

RANDOM_STATE = 42


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def create_models():

    return {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            min_samples_leaf=2
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            min_samples_leaf=2
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=2,
            random_state=RANDOM_STATE
        )
    }


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 75)
    print("NASA GROUPED CROSS-BATTERY MODEL EVALUATION")
    print("=" * 75)

    all_predictions = []
    all_metrics = []

    for target in TARGETS:

        print("\n" + "=" * 75)
        print(f"TARGET: {target}")
        print("=" * 75)

        for fold in range(1, 5):

            train_path = (
                VALIDATION_DIR /
                f"{target}_fold_{fold}_train.csv"
            )

            test_path = (
                VALIDATION_DIR /
                f"{target}_fold_{fold}_test.csv"
            )

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            excluded = {
                "Battery_ID",
                "Cycle_Number",
                "Record_Index",
                "Timestamp",
                "Discharge_Capacity_Ah",
                "SOH_Initial",
                "SOH_Nominal",
                target
            }

            feature_columns = [
                col for col in train_df.columns
                if col not in excluded
            ]

            X_train = train_df[feature_columns]
            X_test = test_df[feature_columns]

            y_train = train_df[target]
            y_test = test_df[target]

            if list(X_train.columns) != list(X_test.columns):
                raise ValueError(
                    f"Feature mismatch in {target}, fold {fold}"
                )

            if X_train.isnull().any().any():
                raise ValueError("Missing training features detected.")

            if X_test.isnull().any().any():
                raise ValueError("Missing testing features detected.")

            held_out_battery = test_df["Battery_ID"].iloc[0]

            if train_df["Battery_ID"].isin(
                test_df["Battery_ID"]
            ).any():

                raise ValueError(
                    "Training and testing batteries overlap."
                )

            print(
                f"\nFold {fold} | Held-out battery: "
                f"{held_out_battery}"
            )

            print(
                f"Training records: {len(train_df)} | "
                f"Testing records: {len(test_df)}"
            )

            models = create_models()

            for model_name, model in models.items():

                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                metrics = calculate_metrics(
                    y_test,
                    predictions
                )

                print(
                    f"{model_name:<22} "
                    f"MAE: {metrics['MAE']:.4f} | "
                    f"RMSE: {metrics['RMSE']:.4f} | "
                    f"R2: {metrics['R2']:.4f}"
                )

                all_metrics.append({
                    "Target": target,
                    "Fold": fold,
                    "Held_Out_Battery": held_out_battery,
                    "Model": model_name,
                    "Training_Records": len(train_df),
                    "Testing_Records": len(test_df),
                    **metrics
                })

                for battery, cycle, actual, predicted in zip(
                    test_df["Battery_ID"],
                    test_df["Cycle_Number"],
                    y_test,
                    predictions
                ):

                    all_predictions.append({
                        "Target": target,
                        "Fold": fold,
                        "Battery_ID": battery,
                        "Cycle_Number": cycle,
                        "Model": model_name,
                        "Actual_SOH": actual,
                        "Predicted_SOH": predicted,
                        "Residual": actual - predicted,
                        "Absolute_Error": abs(actual - predicted)
                    })

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.DataFrame(all_predictions)

    metrics_path = OUTPUT_DIR / "NASA_grouped_model_metrics.csv"

    predictions_path = (
        OUTPUT_DIR / "NASA_grouped_model_predictions.csv"
    )

    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    # ========================================================
    # AGGREGATE METRICS ACROSS ALL HELD-OUT BATTERIES
    # ========================================================

    print("\n" + "=" * 75)
    print("AGGREGATE CROSS-BATTERY PERFORMANCE")
    print("=" * 75)

    aggregate_results = []

    for (target, model_name), group in predictions_df.groupby(
        ["Target", "Model"]
    ):

        actual = group["Actual_SOH"]
        predicted = group["Predicted_SOH"]

        result = calculate_metrics(actual, predicted)

        aggregate_results.append({
            "Target": target,
            "Model": model_name,
            "Total_Test_Records": len(group),
            **result
        })

    aggregate_df = pd.DataFrame(aggregate_results)

    aggregate_path = (
        OUTPUT_DIR / "NASA_grouped_model_aggregate_metrics.csv"
    )

    aggregate_df.to_csv(aggregate_path, index=False)

    print(
        aggregate_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ========================================================
    # BEST MODEL PER TARGET
    # ========================================================

    print("\n" + "=" * 75)
    print("BEST MODEL PER TARGET (LOWEST AGGREGATE MAE)")
    print("=" * 75)

    best_models = {}

    for target in TARGETS:

        target_results = aggregate_df[
            aggregate_df["Target"] == target
        ].sort_values("MAE")

        best = target_results.iloc[0]

        best_models[target] = {
            "Model": best["Model"],
            "MAE": float(best["MAE"]),
            "RMSE": float(best["RMSE"]),
            "R2": float(best["R2"])
        }

        print(
            f"{target}: {best['Model']} | "
            f"MAE: {best['MAE']:.4f} | "
            f"RMSE: {best['RMSE']:.4f} | "
            f"R2: {best['R2']:.4f}"
        )

    best_path = OUTPUT_DIR / "NASA_best_models.json"

    with open(best_path, "w", encoding="utf-8") as file:
        json.dump(best_models, file, indent=4)

    print("\n" + "=" * 75)
    print("NASA GROUPED MODEL EVALUATION COMPLETED")
    print("=" * 75)

    print(f"\nMetrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Aggregate metrics: {aggregate_path}")
    print(f"Best models: {best_path}")


if __name__ == "__main__":
    main()