
import pandas as pd
import numpy as np
from scipy.io import loadmat
from pathlib import Path
from datetime import datetime

# File paths
source = Path("datasets/NASA/B0018.mat")
output = Path("outputs/nasa/B0018_discharge_features.csv")

battery_id = "B0018"
nominal_capacity = 2.0

# Load NASA MAT file
mat = loadmat(source)
cycles = mat[battery_id][0, 0]["cycle"][0]

records = []
discharge_cycle = 0
skipped = 0

for record_index, cycle in enumerate(cycles):

    if str(cycle["type"][0]) != "discharge":
        continue

    discharge_cycle += 1
    data = cycle["data"][0, 0]

    try:
        voltage = np.asarray(
            data["Voltage_measured"], dtype=float
        ).flatten()

        current = np.asarray(
            data["Current_measured"], dtype=float
        ).flatten()

        temperature = np.asarray(
            data["Temperature_measured"], dtype=float
        ).flatten()

        time_values = np.asarray(
            data["Time"], dtype=float
        ).flatten()

        capacity = float(data["Capacity"][0, 0])

        ambient_temperature = float(
            cycle["ambient_temperature"][0][0]
        )

        if not (
            len(voltage) == len(current)
            == len(temperature) == len(time_values)
        ):
            skipped += 1
            continue

        if len(voltage) < 2:
            skipped += 1
            continue

        duration = float(time_values[-1] - time_values[0])

        if duration <= 0:
            skipped += 1
            continue

        matlab_time = cycle["time"][0]

        timestamp = datetime(
            int(matlab_time[0]),
            int(matlab_time[1]),
            int(matlab_time[2]),
            int(matlab_time[3]),
            int(matlab_time[4]),
            int(matlab_time[5])
        )

        records.append({
            "Battery_ID": battery_id,
            "Cycle_Number": discharge_cycle,
            "Record_Index": record_index,
            "Timestamp": timestamp,
            "Ambient_Temperature_C": ambient_temperature,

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

            "Discharge_Capacity_Ah": capacity,
            "SOH_Nominal": capacity / nominal_capacity * 100,
            "SOH_Initial": None
        })

    except (ValueError, TypeError, IndexError, KeyError):
        skipped += 1

df = pd.DataFrame(records)

# Calculate SOH relative to first measured discharge
initial_capacity = df["Discharge_Capacity_Ah"].iloc[0]

df["SOH_Initial"] = (
    df["Discharge_Capacity_Ah"] / initial_capacity * 100
)

# Save output
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("=" * 60)
print("B0018 DISCHARGE FEATURE EXTRACTION")
print("=" * 60)

print("Output:", output)
print("Extracted records:", len(df))
print("Skipped records:", skipped)
print("Expected discharge records:", 132)
print("Dataset shape:", df.shape)
print("Duplicate cycles:", df["Cycle_Number"].duplicated().sum())
print("Duplicate record indices:", df["Record_Index"].duplicated().sum())
print("Missing values:", df.isnull().sum().sum())
print("Non-positive durations:",
      (df["Discharge_Duration_s"] <= 0).sum())
print("Invalid sample counts:",
      (df["Sample_Count"] < 2).sum())

print("\nFirst 5 records:")
print(df.head().to_string(index=False))

print("\nLast 5 records:")
print(df.tail().to_string(index=False))
