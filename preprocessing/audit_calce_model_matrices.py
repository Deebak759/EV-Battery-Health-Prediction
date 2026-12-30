
from pathlib import Path
import pandas as pd

BASE_DIR = Path("outputs/calce/model_matrices")
FILES = {
    "SOH_Initial": BASE_DIR / "CALCE_model_SOH_Initial.csv",
    "SOH_Rated": BASE_DIR / "CALCE_model_SOH_Rated.csv",
}

ID_COLUMNS = ["Battery_ID", "Global_Cycle", "File", "Session_Cycle"]

FORBIDDEN_FEATURES = [
    "Discharge_Capacity_Ah",
    "SOH_Initial",
    "SOH_Rated",
]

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
    "Current_Std",
    "Discharge_Duration_s",
    "Sample_Count",
    "Discharge_Energy_Wh",
    "Partial_Discharge_Flag",
    "Low_Sample_Flag",
    "Full_Discharge_Flag",
]

print("========== CALCE MODEL MATRIX AUDIT ==========")

for target, file_path in FILES.items():
    print(f"\n\n========== {target} ==========")

    df = pd.read_csv(file_path)

    actual_features = [
        col for col in df.columns
        if col not in ID_COLUMNS + [target]
    ]

    # Basic checks
    print("\n--- Basic information ---")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Missing values:", df.isna().sum().sum())
    print("Duplicate battery-cycle records:",
          df.duplicated(["Battery_ID", "Global_Cycle"]).sum())

    print("\nBattery-wise records:")
    print(df["Battery_ID"].value_counts().sort_index())

    # Leakage checks
    print("\n--- Leakage checks ---")
    leakage_found = [
        col for col in actual_features
        if col in FORBIDDEN_FEATURES
    ]

    print("Forbidden features found:", leakage_found)
        print("Discharge capacity present:",
          "Discharge_Capacity_Ah" in df.columns)

    # Feature availability
    print("\n--- Feature columns ---")
    print(actual_features)

    missing_expected = set(FEATURES) - set(actual_features)
    unexpected = set(actual_features) - set(FEATURES)

    print("Missing expected features:", sorted(missing_expected))
    print("Unexpected features:", sorted(unexpected))

    # Target statistics
    print("\n--- Target statistics ---")
    print(df[target].describe())

    # Feature ranges
    print("\n--- Feature ranges ---")
    print(df[FEATURES].describe().T[
        ["min", "mean", "max", "std"]
    ].round(4))

    # Flag checks
    print("\n--- Data quality flags ---")
    for flag in [
        "Partial_Discharge_Flag",
        "Low_Sample_Flag",
        "Full_Discharge_Flag",
    ]:
        print(f"\n{flag}:")
        print(df[flag].value_counts(dropna=False).sort_index())

    # Correlation with target
    print("\n--- Feature correlations with target ---")
    correlations = (
        df[FEATURES + [target]]
        .corr(numeric_only=True)[target]
        .drop(target)
        .sort_values(key=lambda x: x.abs(), ascending=False)
    )
    print(correlations.round(4))

    # Automatic checks
    assert df.isna().sum().sum() == 0, "Missing values detected"
    assert df.duplicated(
        ["Battery_ID", "Global_Cycle"]
    ).sum() == 0, "Duplicate records detected"
    assert not leakage_found, "Leakage columns detected"
    assert not missing_expected, "Expected features are missing"
    assert not unexpected, "Unexpected features found"

    print("\nBasic structural checks: PASSED")

print("\n========== AUDIT COMPLETED ==========")
