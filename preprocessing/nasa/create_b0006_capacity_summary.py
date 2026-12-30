
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAT_FILE = PROJECT_ROOT / "datasets" / "NASA" / "B0006.mat"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "nasa" / "B0006_capacity_summary.csv"

NOMINAL_CAPACITY_AH = 2.0


# --------------------------------------------------
# LOAD NASA DATA
# --------------------------------------------------

print("=" * 70)
print("NASA B0006 CAPACITY SUMMARY EXTRACTION")
print("=" * 70)

mat_data = loadmat(MAT_FILE)
cycles = mat_data["B0006"][0, 0]["cycle"][0]

results = []

discharge_cycle_number = 0


# --------------------------------------------------
# EXTRACT DISCHARGE CAPACITY
# --------------------------------------------------

for record_index, cycle in enumerate(cycles):

    cycle_type = str(cycle["type"][0])

    if cycle_type != "discharge":
        continue

    discharge_cycle_number += 1

    data = cycle["data"][0, 0]

    capacity = float(data["Capacity"][0, 0])

    if not np.isfinite(capacity) or capacity <= 0:
        raise ValueError(
            f"Invalid capacity at record index {record_index}: {capacity}"
        )

    ambient_temperature = float(
        cycle["ambient_temperature"][0][0]
    )

    matlab_time = cycle["time"][0]

    timestamp = pd.Timestamp(
        year=int(matlab_time[0]),
        month=int(matlab_time[1]),
        day=int(matlab_time[2]),
        hour=int(matlab_time[3]),
        minute=int(matlab_time[4]),
    ) + pd.to_timedelta(float(matlab_time[5]), unit="s")

    results.append({
        "Battery_ID": "B0006",
        "Cycle_Number": discharge_cycle_number,
        "Record_Index": record_index,
        "Timestamp": timestamp,
        "Ambient_Temperature_C": ambient_temperature,
        "Discharge_Capacity_Ah": capacity,
    })


# --------------------------------------------------
# CREATE DATAFRAME AND CALCULATE SOH
# --------------------------------------------------

df = pd.DataFrame(results)

if df.empty:
    raise ValueError("No discharge cycles found in B0006.")

initial_capacity = df["Discharge_Capacity_Ah"].iloc[0]

df["SOH_Nominal"] = (
    df["Discharge_Capacity_Ah"] / NOMINAL_CAPACITY_AH
) * 100

df["SOH_Initial"] = (
    df["Discharge_Capacity_Ah"] / initial_capacity
) * 100


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

print("\nCAPACITY SUMMARY")
print("-" * 70)

print("Battery ID:", "B0006")
print("Discharge cycles:", len(df))
print("Initial capacity (Ah):", initial_capacity)
print("Minimum capacity (Ah):", df["Discharge_Capacity_Ah"].min())
print("Maximum capacity (Ah):", df["Discharge_Capacity_Ah"].max())
print("Nominal capacity (Ah):", NOMINAL_CAPACITY_AH)
print("EOL reference capacity (Ah):", 1.4)

print("\nFIRST 5 DISCHARGE CYCLES")
print(df.head().to_string(index=False))

print("\nLAST 5 DISCHARGE CYCLES")
print(df.tail().to_string(index=False))

print("\nVALIDATION")
print("-" * 70)

print("Duplicate cycle numbers:", df["Cycle_Number"].duplicated().sum())
print("Duplicate record indices:", df["Record_Index"].duplicated().sum())
print("Missing values:", df.isnull().sum().sum())

if (df["Discharge_Capacity_Ah"] > NOMINAL_CAPACITY_AH).any():
    print("NOTE: Some measured capacities exceed nominal capacity.")

if (df["SOH_Nominal"] < 0).any():
    raise ValueError("Negative SOH values detected.")

if (df["SOH_Initial"] <= 0).any():
    raise ValueError("Invalid initial SOH values detected.")


# --------------------------------------------------
# SAVE CSV
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

print("\nOUTPUT FILE:")
print(OUTPUT_FILE)

print("\n" + "=" * 70)

if (
    len(df) == 168
    and not df.isnull().any().any()
    and not df["Record_Index"].duplicated().any()
    and not df["Cycle_Number"].duplicated().any()
):
    print("B0006 CAPACITY SUMMARY CREATED SUCCESSFULLY")
else:
    print("WARNING: REVIEW VALIDATION RESULTS")

print("=" * 70)
