
from pathlib import Path
import pandas as pd

INPUT_DIR = Path("outputs/calce/model_matrices")
OUTPUT_DIR = Path("outputs/calce/full_discharge")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = ["SOH_Initial", "SOH_Rated"]

print("========== CALCE FULL-DISCHARGE DATASETS ==========")

for target in TARGETS:

    input_file = INPUT_DIR / f"CALCE_model_{target}.csv"
    output_file = OUTPUT_DIR / f"CALCE_full_discharge_{target}.csv"

    df = pd.read_csv(input_file)

    original_count = len(df)

    # Keep only verified complete discharge records
    clean_df = df[
        df["Partial_Discharge_Flag"] == 0
    ].copy()

    # Sort for easier inspection
    clean_df = clean_df.sort_values(
        ["Battery_ID", "Global_Cycle"]
    ).reset_index(drop=True)

    # Validation
    duplicates = clean_df.duplicated(
        ["Battery_ID", "Global_Cycle"]
    ).sum()

    missing = clean_df.isna().sum().sum()

    assert len(clean_df) == original_count - 4
    assert clean_df["Partial_Discharge_Flag"].sum() == 0
    assert duplicates == 0
    assert missing == 0

    # Save clean dataset
    clean_df.to_csv(output_file, index=False)

    print(f"\nTarget: {target}")
    print("Original rows:", original_count)
    print("Excluded incomplete cycles:", original_count - len(clean_df))
    print("Remaining rows:", len(clean_df))
    print("Missing values:", missing)
    print("Duplicate battery-cycle records:", duplicates)

    print("\nBattery-wise records:")
    print(clean_df["Battery_ID"].value_counts().sort_index())

    print("\nLow-sample records retained:",
          clean_df["Low_Sample_Flag"].sum())

    print("Saved:", output_file)

print("\nFull-discharge dataset preparation completed.")
