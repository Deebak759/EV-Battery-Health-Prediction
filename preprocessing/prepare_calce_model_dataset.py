
from pathlib import Path
import pandas as pd

INPUT_FILE = Path("outputs/calce/CALCE_master_discharge_features.csv")
OUTPUT_FILE = Path("outputs/calce/CALCE_model_dataset.csv")

df = pd.read_csv(INPUT_FILE)

# Four verified incomplete discharge cycles
PARTIAL_CYCLES = {
    ("CS2_35", 104),
    ("CS2_35", 364),
    ("CS2_37", 280),
    ("CS2_38", 278),
}

# Mark incomplete discharge records
df["Partial_Discharge_Flag"] = df.apply(
    lambda row: int(
        (row["Battery_ID"], int(row["Global_Cycle"]))
        in PARTIAL_CYCLES
    ),
    axis=1,
)

# Mark records with fewer than 30 samples
df["Low_Sample_Flag"] = (
    df["Sample_Count"] < 30
).astype(int)

# Full discharge flag
df["Full_Discharge_Flag"] = (
    1 - df["Partial_Discharge_Flag"]
)

# Save without deleting any records
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("========== UPDATED CALCE MODEL DATASET ==========")
print("Total rows:", len(df))
print("Total columns:", len(df.columns))
print("Missing values:", df.isna().sum().sum())

print("\nPartial discharge records:")
print(df["Partial_Discharge_Flag"].value_counts())

print("\nVerified incomplete cycles:")
print(
    df.loc[
        df["Partial_Discharge_Flag"] == 1,
        ["Battery_ID", "Global_Cycle", "File", "Session_Cycle"]
    ].to_string(index=False)
)

print("\nLow-sample records:")
print(df["Low_Sample_Flag"].value_counts())

print("\nBattery-wise counts:")
print(df["Battery_ID"].value_counts().sort_index())

print("\nSaved:", OUTPUT_FILE)
print("Dataset preparation completed.")
