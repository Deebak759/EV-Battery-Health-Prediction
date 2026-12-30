
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "outputs" / "calce" / "full_discharge"
    / "CALCE_full_discharge_SOH_Initial.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "calce" / "final_model"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "SOH_Initial"

FEATURES = [
    "Voltage_Mean",
    "Voltage_Min",
    "Voltage_Max",
    "Voltage_Std",
    "Voltage_Start",
    "Voltage_End",
    "Voltage_Drop",
    "Current_Mean",
    "Current_Abs_Mean",
    "Current_Min",
    "Current_Max",
    "Current_Std"
]

PARAM_GRID = {
    "n_estimators": [200, 300],
    "max_depth": [None, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": [0.7, 1.0]
}

print("=" * 75)
print("FINAL CALCE EXTRA TREES MODEL TRAINING")
print("=" * 75)

df = pd.read_csv(INPUT_FILE)

required = ["Battery_ID", "Global_Cycle", TARGET] + FEATURES

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

df = df.dropna(subset=required).copy()

if df.duplicated(["Battery_ID", "Global_Cycle"]).any():
    raise ValueError("Duplicate battery-cycle records detected.")

if len(df) != 3911:
    raise ValueError(f"Expected 3911 records, found {len(df)}")

if df["Battery_ID"].nunique() != 4:
    raise ValueError("Expected four CALCE batteries.")

X = df[FEATURES]
y = df[TARGET]
groups = df["Battery_ID"]

print("\nTraining records:", len(df))
print("Batteries:", sorted(df["Battery_ID"].unique()))
print("Features:", len(FEATURES))

print("\nBattery distribution:")
print(df["Battery_ID"].value_counts().sort_index())

print("\nRunning grouped cross-validation...")

cv = GroupKFold(n_splits=4)

base_model = ExtraTreesRegressor(
    random_state=42,
    n_jobs=-1
)

search = GridSearchCV(
    estimator=base_model,
    param_grid=PARAM_GRID,
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=1,
    refit=True,
    verbose=1,
    return_train_score=False
)

search.fit(X, y, groups=groups)

best_model = search.best_estimator_

print("\nBest grouped CV MAE:", -search.best_score_)
print("Selected parameters:")
print(search.best_params_)

print("\nTraining final model on all records...")

best_model.fit(X, y)

# Save trained model.
model_file = OUTPUT_DIR / "CALCE_final_extra_trees_model.joblib"
joblib.dump(best_model, model_file)

# Save model configuration.
configuration = {
    "model": "ExtraTreesRegressor",
    "target": TARGET,
    "features": FEATURES,
    "best_parameters": search.best_params_,
    "random_state": 42,
    "training_records": len(df),
    "batteries": sorted(df["Battery_ID"].unique()),
    "validation": "4-fold GroupKFold grouped by Battery_ID",
    "selection_metric": "MAE"
}

config_file = OUTPUT_DIR / "CALCE_final_model_configuration.json"

with open(config_file, "w", encoding="utf-8") as f:
    json.dump(configuration, f, indent=4)

# Save grouped CV parameter results.
cv_results = pd.DataFrame(search.cv_results_)

cv_file = OUTPUT_DIR / "CALCE_final_model_cv_results.csv"
cv_results.to_csv(cv_file, index=False)

print("\n" + "=" * 75)
print("FINAL MODEL SUMMARY")
print("=" * 75)

print("Training records:", len(df))
print("Features:", len(FEATURES))
print("Best grouped CV MAE:", round(-search.best_score_, 4))
print("Final model:", model_file)
print("Configuration:", config_file)
print("CV results:", cv_file)

print("\nFINAL CALCE MODEL TRAINING COMPLETED")
