
import pandas as pd
from pathlib import Path

# Input files
input_folder = Path("outputs/nasa")

battery_files = [
    "B0005_discharge_features.csv",
    "B0006_discharge_features.csv",
    "B0007_discharge_features.csv",
    "B0018_discharge_features.csv"
]

# Output file
output_file = input_folder / "NASA_master_discharge_features.csv"

datasets = []

print("=" * 65)
print("NASA MASTER FEATURE DATASET CREATION")
print("=" * 65)

# Load and validate individual datasets
for filename in battery_files:

    file_path = input_folder / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    df = pd.read_csv(file_path)

    print(f"\nLoaded: {filename}")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Missing values:", df.isnull().sum().sum())

    if len(df.columns) != 26:
        raise ValueError(f"Unexpected column count in {filename}")

    if df.isnull().sum().sum() != 0:
        raise ValueError(f"Missing values found in {filename}")

    datasets.append(df)

# Check identical column names and order
reference_columns = list(datasets[0].columns)

for df in datasets[1:]:
    if list(df.columns) != reference_columns:
        raise ValueError("Column names or order do not match!")

# Combine datasets
master_df = pd.concat(datasets, ignore_index=True)

# Sort by battery and cycle
master_df = master_df.sort_values(
    ["Battery_ID", "Cycle_Number"]
).reset_index(drop=True)

# Validate total rows
expected_rows = 636

if len(master_df) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} rows, got {len(master_df)}"
    )

# Validate battery-wise records
expected_counts = {
    "B0005": 168,
    "B0006": 168,
    "B0007": 168,
    "B0018": 132
}

actual_counts = master_df["Battery_ID"].value_counts().to_dict()

if actual_counts != expected_counts:
    raise ValueError(
        f"Battery record counts do not match: {actual_counts}"
    )

# Validate duplicate battery-cycle combinations
duplicates = master_df.duplicated(
    subset=["Battery_ID", "Cycle_Number"]
).sum()

if duplicates != 0:
    raise ValueError("Duplicate battery-cycle records found!")

# Save master dataset
master_df.to_csv(output_file, index=False)

print("\n" + "=" * 65)
print("NASA MASTER DATASET CREATED SUCCESSFULLY")
print("=" * 65)

print("Output:", output_file)
print("Total records:", len(master_df))
print("Total columns:", len(master_df.columns))
print("Missing values:", master_df.isnull().sum().sum())
print("Duplicate battery-cycle records:", duplicates)

print("\nBattery-wise record counts:")
print(master_df["Battery_ID"].value_counts().sort_index())

print("\nDataset shape:", master_df.shape)

print("\nFirst 5 records:")
print(master_df.head().to_string(index=False))

print("\nLast 5 records:")
print(master_df.tail().to_string(index=False))
