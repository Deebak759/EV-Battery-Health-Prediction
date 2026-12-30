
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "outputs" / "nasa"
    / "model_dataset" / "NASA_model_dataset.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "nasa" / "final_model"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "Ambient_Temperature_C",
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
    "Current_Std",
    "Temperature_Mean",
    "Temperature_Min",
    "Temperature_Max",
    "Temperature_Std"
]

TARGETS = [
    "SOH_Initial",
    "SOH_Nominal"
]


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def create_final_models():

    return {
        "SOH_Initial": LinearRegression(),

        "SOH_Nominal": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=2,
            random_state=RANDOM_STATE
        )
    }


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print("=" * 75)
    print("FINAL NASA MODEL TRAINING")
    print("=" * 75)

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    required = (
        ["Battery_ID", "Cycle_Number"]
        + FEATURES
        + TARGETS
    )

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = df.dropna(subset=required).copy()

    if len(df) != 636:
        raise ValueError(
            f"Expected 636 records, found {len(df)}"
        )

    if df["Battery_ID"].nunique() != 4:
        raise ValueError("Expected four NASA batteries.")

    if df.duplicated(
        ["Battery_ID", "Cycle_Number"]
    ).any():
        raise ValueError("Duplicate battery-cycle records found.")

    X = df[FEATURES]

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values detected.")

    if not np.isfinite(
        df[TARGETS].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite target values detected.")

    print("\nDataset records:", len(df))
    print("Batteries:", sorted(df["Battery_ID"].unique()))
    print("Input features:", len(FEATURES))

    # --------------------------------------------------------
    # TRAIN FINAL MODELS
    # --------------------------------------------------------

    models = create_final_models()

    configurations = {
        "dataset": "NASA",
        "training_records": len(df),
        "batteries": sorted(df["Battery_ID"].unique()),
        "features": FEATURES,
        "validation_used_for_model_selection":
            "4-fold leave-one-battery-out grouped validation",
        "training_strategy":
            "Final refit using all 636 records after model selection",
        "random_state": RANDOM_STATE,
        "models": {}
    }

    for target in TARGETS:

        print("\n" + "-" * 75)
        print("TARGET:", target)
        print("-" * 75)

        model = models[target]
        y = df[target]

        model.fit(X, y)

        predictions = model.predict(X)

        if not np.isfinite(predictions).all():
            raise ValueError(
                f"Invalid predictions generated for {target}"
            )

        model_filename = (
            f"NASA_{target}_model.joblib"
        )

        model_path = OUTPUT_DIR / model_filename

        joblib.dump(model, model_path)

        print("Model:", type(model).__name__)
        print("Training records:", len(X))
        print("Saved:", model_path)

        configurations["models"][target] = {
            "model_type": type(model).__name__,
            "filename": model_filename,
            "features": FEATURES,
            "training_records": len(df)
        }

        # ----------------------------------------------------
        # SAVE TRAINING PREDICTION SUMMARY
        # ----------------------------------------------------

        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            r2_score
        )

        metrics = {
            "Target": target,
            "Model": type(model).__name__,
            "Training_Records": len(df),
            "Training_MAE": float(
                mean_absolute_error(y, predictions)
            ),
            "Training_RMSE": float(
                np.sqrt(mean_squared_error(y, predictions))
            ),
            "Training_R2": float(
                r2_score(y, predictions)
            )
        }

        print("\nTraining fit metrics:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

    # --------------------------------------------------------
    # SAVE CONFIGURATION
    # --------------------------------------------------------

    config_path = (
        OUTPUT_DIR / "NASA_final_model_configuration.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            configurations,
            file,
            indent=4
        )

    print("\nConfiguration saved:", config_path)

    # --------------------------------------------------------
    # RELOAD AND VERIFY MODELS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("MODEL RELOAD AND VERIFICATION")
    print("=" * 75)

    verification_results = []

    for target in TARGETS:

        model_filename = (
            f"NASA_{target}_model.joblib"
        )

        model_path = OUTPUT_DIR / model_filename

        loaded_model = joblib.load(model_path)

        test_input = X.iloc[[0]]

        prediction = loaded_model.predict(test_input)

        if len(prediction) != 1:
            raise ValueError(
                f"Unexpected prediction shape for {target}"
            )

        if not np.isfinite(prediction).all():
            raise ValueError(
                f"Invalid prediction after reload for {target}"
            )

        verification_results.append({
            "Target": target,
            "Prediction": float(prediction[0]),
            "Status": "PASSED"
        })

        print(
            f"{target}: {prediction[0]:.4f} | PASSED"
        )

    verification_path = (
        OUTPUT_DIR / "NASA_model_verification.csv"
    )

    pd.DataFrame(
        verification_results
    ).to_csv(
        verification_path,
        index=False
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL NASA MODEL TRAINING COMPLETED")
    print("=" * 75)

    print("\nGenerated files:")

    for file in sorted(OUTPUT_DIR.iterdir()):
        if file.is_file():
            print(
                f"{file.name} | "
                f"{file.stat().st_size / 1024:.2f} KB"
            )

    print("\nBoth NASA models successfully saved and verified.")


if __name__ == "__main__":
    main()
