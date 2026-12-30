
from pathlib import Path
import pandas as pd

INPUT_DIR = Path("outputs/calce/full_discharge")
OUTPUT_DIR = Path("outputs/calce/grouped_validation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATTERIES = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]
TARGETS = ["SOH_Initial", "SOH_Rated"]

# Candidate predictors available after a completed discharge.
# Identifier and metadata columns are deliberately excluded.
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
    "Low_Sample_Flag",
]

ID_COLUMNS = ["Battery_ID", "Global_Cycle", "File", "Session_Cycle"]

print("========== CALCE GROUPED VALIDATION PREPARATION ==========")

for target in TARGETS:
    input_file = INPUT_DIR / f"CALCE_full_discharge_{target}.csv"
    df = pd.read_csv(input_file)

    required = ID_COLUMNS + FEATURES + [target]
    missing_columns = sorted(set(required) - set(df.columns))

    assert not missing_columns, f"Missing columns: {missing_columns}"
    assert df["Battery_ID"].nunique() == 4
    assert set(df["Battery_ID"].unique()) == set(BATTERIES)
    assert df[required].isna().sum().sum() == 0
    assert df.duplicated(["Battery_ID", "Global_Cycle"]).sum() == 0

    print(f"\nTarget: {target}")
    print(f"Total records: {len(df)}")

    for fold_number, test_battery in enumerate(BATTERIES, start=1):
        train_df = df[df["Battery_ID"] != test_battery].copy()
        test_df = df[df["Battery_ID"] == test_battery].copy()

        # Save identifiers and target separately from predictors.
        train_output = train_df[ID_COLUMNS + FEATURES + [target]]
        test_output = test_df[ID_COLUMNS + FEATURES + [target]]

        train_file = OUTPUT_DIR / f"{target}_fold_{fold_number}_train.csv"
        test_file = OUTPUT_DIR / f"{target}_fold_{fold_number}_test.csv"

        train_output.to_csv(train_file, index=False)
        test_output.to_csv(test_file, index=False)

        assert test_df["Battery_ID"].nunique() == 1
        assert test_df["Battery_ID"].iloc[0] == test_battery
        assert test_df["Battery_ID"].isin(train_df["Battery_ID"]).sum() == 0
        assert len(train_df) + len(test_df) == len(df)

        print(f"\nFold {fold_number}:")
        print(f"Test battery: {test_battery}")
        print(f"Training records: {len(train_df)}")
        print(f"Testing records: {len(test_df)}")
        print(f"Training batteries: {sorted(train_df['Battery_ID'].unique())}")
        print(f"Saved: {train_file}")
        print(f"Saved: {test_file}")

print("\nAll grouped validation folds created successfully.")
