
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAT_FILE = PROJECT_ROOT / "datasets" / "NASA" / "B0005.mat"
CAPACITY_FILE = PROJECT_ROOT / "outputs" / "nasa" / "B0005_capacity_summary.csv"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "nasa" / "B0005_discharge_features.csv"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 75)
print("NASA B0005 DISCHARGE FEATURE EXTRACTION")
print("=" * 75)

mat_data = loadmat(MAT_FILE)
cycles = mat_data["B0005"]["cycle"][0, 0][0]

capacity_df = pd.read_csv(CAPACITY_FILE)
capacity_lookup = capacity_df.set_index("Record_Index").to_dict(orient="index")

results = []
skipped = []


# --------------------------------------------------
# EXTRACT FEATURES
# --------------------------------------------------

for record_index, cycle in enumerate(cycles):

    cycle_type = str(cycle["type"][0])

    if cycle_type != "discharge":
        continue

    try:
        data = cycle["data"][0, 0]

        voltage = np.asarray(
            data["Voltage_measured"]
        ).flatten()

        current = np.asarray(
            data["Current_measured"]
        ).flatten()

        temperature = np.asarray(
            data["Temperature_measured"]
        ).flatten()

        time_values = np.asarray(
            data["Time"]
        ).flatten()

        arrays = [voltage, current, temperature, time_values]

        if any(len(arr) == 0 for arr in arrays):
            raise ValueError("Empty measurement array")

        if len({len(arr) for arr in arrays}) != 1:
            raise ValueError("Measurement arrays have unequal lengths")

        if not all(np.isfinite(arr).all() for arr in arrays):
            raise ValueError("Non-finite measurement values")

        if np.any(np.diff(time_values) < 0):
            raise ValueError("Time values are not in chronological order")

        if record_index not in capacity_lookup:
            raise ValueError("Capacity summary entry not found")

        capacity_info = capacity_lookup[record_index]

        duration = float(time_values[-1] - time_values[0])

        if duration <= 0:
            raise ValueError("Invalid discharge duration")

        row = {
            "Battery_ID": "B0005",
            "Cycle_Number": int(capacity_info["Cycle_Number"]),
            "Record_Index": record_index,
            "Timestamp": capacity_info["Timestamp"],
            "Ambient_Temperature_C": capacity_info["Ambient_Temperature_C"],

            "Voltage_Mean": np.mean(voltage),
            "Voltage_Min": np.min(voltage),
            "Voltage_Max": np.max(voltage),
            "Voltage_Std": np.std(voltage),
            "Voltage_Start": voltage[0],
            "Voltage_End": voltage[-1],
            "Voltage_Drop": voltage[0] - voltage[-1],

            "Current_Mean": np.mean(current),
            "Current_Abs_Mean": np.mean(np.abs(current)),
            "Current_Min": np.min(current),
            "Current_Max": np.max(current),
            "Current_Std": np.std(current),

            "Temperature_Mean": np.mean(temperature),
            "Temperature_Min": np.min(temperature),
            "Temperature_Max": np.max(temperature),
            "Temperature_Std": np.std(temperature),

            "Discharge_Duration_s": duration,
            "Sample_Count": len(voltage),

            "Discharge_Capacity_Ah": capacity_info["Discharge_Capacity_Ah"],
            "SOH_Nominal": capacity_info["SOH_Nominal"],
            "SOH_Initial": capacity_info["SOH_Initial"],
        }

        results.append(row)

    except Exception as error:
        skipped.append((record_index, str(error)))


# --------------------------------------------------
# CREATE AND SAVE DATASET
# --------------------------------------------------

features_df = pd.DataFrame(results)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
features_df.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

print("\nFEATURE EXTRACTION SUMMARY")
print("-" * 75)

print("Extracted discharge cycles:", len(features_df))
print("Skipped records:", len(skipped))
print("Expected discharge cycles:", len(capacity_df))

if skipped:
    print("\nSkipped records:")
    for record_index, reason in skipped:
        print(f"Record {record_index}: {reason}")

print("\nDATA VALIDATION")
print("-" * 75)

print("Duplicate cycle numbers:", features_df["Cycle_Number"].duplicated().sum())
print("Duplicate record indices:", features_df["Record_Index"].duplicated().sum())
print("Missing values:", features_df.isnull().sum().sum())
print("Non-positive durations:", (features_df["Discharge_Duration_s"] <= 0).sum())
print("Invalid sample counts:", (features_df["Sample_Count"] <= 0).sum())

print("\nFEATURE PREVIEW")
print(features_df.head())

print("\nOUTPUT FILE:")
print(OUTPUT_FILE)

print("\n" + "=" * 75)

if (
    len(features_df) == len(capacity_df)
    and not skipped
    and not features_df.isnull().any().any()
    and not features_df["Record_Index"].duplicated().any()
    and not features_df["Cycle_Number"].duplicated().any()
):
    print("B0005 FEATURE EXTRACTION COMPLETED SUCCESSFULLY")
else:
    print("WARNING: REVIEW VALIDATION RESULTS")

print("=" * 75)
