
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


INPUT_DIR = Path("outputs/calce/grouped_validation")
OUTPUT_DIR = Path("outputs/calce/model_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = ["SOH_Initial", "SOH_Rated"]

FULL_FEATURES = [
    "Voltage_Mean", "Voltage_Min", "Voltage_Max",
    "Voltage_Std", "Voltage_Start", "Voltage_End",
    "Voltage_Drop", "Current_Mean", "Current_Abs_Mean",
    "Current_Min", "Current_Max", "Current_Std",
    "Discharge_Duration_s", "Sample_Count",
    "Discharge_Energy_Wh", "Low_Sample_Flag",
]

CONSERVATIVE_FEATURES = [
    "Voltage_Mean", "Voltage_Min", "Voltage_Max",
    "Voltage_Std", "Voltage_Start", "Voltage_End",
    "Voltage_Drop", "Current_Mean", "Current_Abs_Mean",
    "Current_Min", "Current_Max", "Current_Std",
    "Low_Sample_Flag",
]

VOLTAGE_CURRENT_FEATURES = [
    "Voltage_Mean", "Voltage_Min", "Voltage_Max",
    "Voltage_Std", "Voltage_Start", "Voltage_End",
    "Voltage_Drop", "Current_Mean", "Current_Abs_Mean",
    "Current_Min", "Current_Max", "Current_Std",
]

FEATURE_GROUPS = {
    "Full_Discharge": FULL_FEATURES,
    "Conservative": CONSERVATIVE_FEATURES,
    "Voltage_Current_Only": VOLTAGE_CURRENT_FEATURES,
}

RANDOM_STATE = 42


def create_models():
    return {
        "Linear_Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LinearRegression(),
        ),
        "Random_Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        "Extra_Trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        "Gradient_Boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=2,
                random_state=RANDOM_STATE,
            ),
        ),
    }


results = []

print("========== CALCE MODEL TRAINING ==========", flush=True)

for target in TARGETS:
    print(f"\nTARGET: {target}", flush=True)

    for group_name, features in FEATURE_GROUPS.items():
        print(f"\nFEATURE GROUP: {group_name}", flush=True)

        for fold in range(1, 5):
            train_file = INPUT_DIR / f"{target}_fold_{fold}_train.csv"
            test_file = INPUT_DIR / f"{target}_fold_{fold}_test.csv"

            train_df = pd.read_csv(train_file)
            test_df = pd.read_csv(test_file)

            train_batteries = set(train_df["Battery_ID"].unique())
            test_batteries = set(test_df["Battery_ID"].unique())

            assert len(test_batteries) == 1
            assert train_batteries.isdisjoint(test_batteries)

            X_train = train_df[features]
            X_test = test_df[features]
            y_train = train_df[target]
            y_test = test_df[target]

            for model_name, model in create_models().items():
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)

                mae = mean_absolute_error(y_test, predictions)
                rmse = np.sqrt(mean_squared_error(y_test, predictions))
                r2 = r2_score(y_test, predictions)

                results.append({
                    "Target": target,
                    "Feature_Group": group_name,
                    "Model": model_name,
                    "Fold": fold,
                    "Test_Battery": next(iter(test_batteries)),
                    "Train_Records": len(train_df),
                    "Test_Records": len(test_df),
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2": r2,
                })

                print(
                    f"Fold {fold} | {model_name} | "
                    f"MAE={mae:.4f} | RMSE={rmse:.4f} | R2={r2:.4f}",
                    flush=True,
                )

results_df = pd.DataFrame(results)

fold_output = OUTPUT_DIR / "CALCE_model_fold_results.csv"
results_df.to_csv(fold_output, index=False)

summary_df = (
    results_df
    .groupby(["Target", "Feature_Group", "Model"])
    .agg(
        Mean_MAE=("MAE", "mean"),
        Std_MAE=("MAE", "std"),
        Mean_RMSE=("RMSE", "mean"),
        Std_RMSE=("RMSE", "std"),
        Mean_R2=("R2", "mean"),
        Std_R2=("R2", "std"),
    )
    .reset_index()
)

summary_output = OUTPUT_DIR / "CALCE_model_summary.csv"
summary_df.to_csv(summary_output, index=False)

print("\n========== MODEL PERFORMANCE SUMMARY ==========", flush=True)
print(
    summary_df.sort_values(
        ["Target", "Feature_Group", "Mean_RMSE"]
    ).to_string(index=False),
    flush=True,
)

print(f"\nFold results saved: {fold_output}", flush=True)
print(f"Summary results saved: {summary_output}", flush=True)
print("\nCALCE model training completed successfully.", flush=True)
