
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "outputs" / "nasa"
    / "NASA_master_discharge_features.csv"
)

OUTPUT_DIR = ROOT / "outputs" / "nasa" / "model_dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

TARGETS = ["SOH_Initial", "SOH_Nominal"]

print("=" * 75)
print("NASA MODEL DATASET PREPARATION")
print("=" * 75)

df = pd.read_csv(INPUT_FILE)

required = [
    "Battery_ID",
    "Cycle_Number",
    "Discharge_Capacity_Ah"
] + FEATURES + TARGETS

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

# Convert numerical columns.
numeric_columns = [
    "Cycle_Number",
    "Discharge_Capacity_Ah"
] + FEATURES + TARGETS

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Validate missing values.
if df[required].isnull().any().any():
    raise ValueError("Missing values detected in required columns.")

# Validate duplicate battery-cycle records.
if df.duplicated(["Battery_ID", "Cycle_Number"]).any():
    raise ValueError("Duplicate battery-cycle records detected.")

# Sort chronologically within each battery.
df = df.sort_values(
    ["Battery_ID", "Cycle_Number"]
).reset_index(drop=True)

# Quality flags.
df["Low_Sample_Flag"] = (
    df["Sample_Count"] < 30
).astype(int)

df["Capacity_Valid_Flag"] = (
    df["Discharge_Capacity_Ah"] > 0
).astype(int)

df["Temperature_Valid_Flag"] = (
    df["Temperature_Mean"] > 0
).astype(int)

# Preserve original SOH values without capping.
if (df["Discharge_Capacity_Ah"] <= 0).any():
    raise ValueError("Non-positive capacity detected.")

if not df["SOH_Initial"].between(0, 150).all():
    raise ValueError("Unexpected SOH_Initial values detected.")

if not df["SOH_Nominal"].between(0, 150).all():
    raise ValueError("Unexpected SOH_Nominal values detected.")

# Save complete modelling dataset.
model_dataset_file = OUTPUT_DIR / "NASA_model_dataset.csv"
df.to_csv(model_dataset_file, index=False)

# Prepare separate target matrices.
# Target values and capacity are excluded from input features.
for target in TARGETS:

    matrix_columns = [
        "Battery_ID",
        "Cycle_Number"
    ] + FEATURES + ["Low_Sample_Flag"]

    matrix = df[matrix_columns + [target]].copy()

    matrix_file = (
        OUTPUT_DIR / f"NASA_model_{target}.csv"
    )

    matrix.to_csv(matrix_file, index=False)

    print(f"\nTarget: {target}")
    print("Records:", len(matrix))
    print("Columns:", len(matrix.columns))
    print("Output:", matrix_file)

print("\n" + "=" * 75)
print("NASA DATASET SUMMARY")
print("=" * 75)

print("Total records:", len(df))
print("Batteries:", df["Battery_ID"].nunique())
print("Missing values:", df[required].isnull().sum().sum())
print(
    "Duplicate battery-cycle records:",
    df.duplicated(["Battery_ID", "Cycle_Number"]).sum()
)

print("\nBattery distribution:")
print(df["Battery_ID"].value_counts().sort_index())

print("\nQuality flags:")
print("Low sample records:", df["Low_Sample_Flag"].sum())
print("Invalid capacity records:", (df["Capacity_Valid_Flag"] == 0).sum())
print("Invalid temperature records:", (df["Temperature_Valid_Flag"] == 0).sum())

print("\n" + "=" * 75)
print("NASA MODEL DATASET PREPARATION COMPLETED")
print("=" * 75)
