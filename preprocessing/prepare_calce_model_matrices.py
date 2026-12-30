
from pathlib import Path
import pandas as pd

# Project paths
INPUT_FILE = Path("outputs/calce/CALCE_model_dataset.csv")
OUTPUT_DIR = Path("outputs/calce/model_matrices")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load prepared CALCE dataset
df = pd.read_csv(INPUT_FILE)

# Columns used only for identification, not model inputs
ID_COLUMNS = [
    "Battery_ID",
    "Global_Cycle",
    "File",
    "Session_Cycle",
]

# Columns that must never be used as predictors
LEAKAGE_COLUMNS = [
    "Discharge_Capacity_Ah",
    "SOH_Rated",
    "SOH_Initial",
]

# Targets to prepare independently
TARGETS = ["SOH_Initial", "SOH_Rated"]

# Features available for modelling
FEATURE_COLUMNS = [
    col for col in df.columns
    if col not in ID_COLUMNS + LEAKAGE_COLUMNS
]

print("========== CALCE MODEL MATRICES ==========")
print(f"Source rows: {len(df)}")
print(f"Candidate feature count: {len(FEATURE_COLUMNS)}")
print("Features:", FEATURE_COLUMNS)

for target in TARGETS:

    # Retain identifiers, candidate features and one target
    selected_columns = ID_COLUMNS + FEATURE_COLUMNS + [target]
    model_df = df[selected_columns].copy()

    # Remove rows with missing values in selected fields
    model_df = model_df.dropna()

    # Separate input features and target
    X = model_df[ID_COLUMNS + FEATURE_COLUMNS]
    y = model_df[target]

    # Verify no target or capacity leakage
    forbidden = set(LEAKAGE_COLUMNS) - {target}
    assert not (set(FEATURE_COLUMNS) & forbidden)
    assert target not in FEATURE_COLUMNS
    assert "Discharge_Capacity_Ah" not in X.columns

    # Save complete modelling matrix
    output_file = OUTPUT_DIR / f"CALCE_model_{target}.csv"
    model_df.to_csv(output_file, index=False)

    print(f"\nTarget: {target}")
    print(f"Rows: {len(model_df)}")
    print(f"Input features: {len(FEATURE_COLUMNS)}")
    print(f"Missing values: {model_df.isna().sum().sum()}")
    print(f"Saved: {output_file}")

print("\nModel matrix preparation completed.")
