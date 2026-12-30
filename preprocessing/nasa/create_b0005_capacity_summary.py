from scipy.io import loadmat
from pathlib import Path
from datetime import datetime
import pandas as pd

# NASA B0005 capacity extraction

SOURCE_FILE = Path("datasets/NASA/B0005.mat")
OUTPUT_FILE = Path("outputs/nasa/B0005_capacity_summary.csv")

NOMINAL_CAPACITY_AH = 2.0

# Load MATLAB data
mat_data = loadmat(SOURCE_FILE)
cycles = mat_data["B0005"][0, 0]["cycle"][0]

results = []
discharge_number = 0
first_discharge_capacity = None

for record_index, cycle in enumerate(cycles):

    cycle_type = str(cycle["type"][0])

    if cycle_type != "discharge":
        continue

    measurements = cycle["data"][0, 0]
    capacity = float(measurements["Capacity"][0, 0])

    if capacity <= 0:
        raise ValueError(f"Invalid capacity at record {record_index}")

    if first_discharge_capacity is None:
        first_discharge_capacity = capacity

    discharge_number += 1

    ambient_temperature = float(
        cycle["ambient_temperature"][0][0]
    )

    # Extract timestamp from MATLAB date vector
    date_values = cycle["time"][0].flatten()

    year = int(date_values[0])
    month = int(date_values[1])
    day = int(date_values[2])
    hour = int(date_values[3])
    minute = int(date_values[4])

    seconds = float(date_values[5])
    whole_seconds = int(seconds)
    microseconds = round(
        (seconds - whole_seconds) * 1_000_000
    )

    # Handle rounding that reaches the next second
    if microseconds == 1_000_000:
        whole_seconds += 1
        microseconds = 0

    timestamp = datetime(
        year, month, day, hour, minute,
        whole_seconds, microseconds
    )

    # Calculate SOH
    soh_nominal = (
        capacity / NOMINAL_CAPACITY_AH
    ) * 100

    soh_initial = (
        capacity / first_discharge_capacity
    ) * 100

    results.append({
        "Battery_ID": "B0005",
        "Cycle_Number": discharge_number,
        "Record_Index": record_index,
        "Timestamp": timestamp,
        "Ambient_Temperature_C": ambient_temperature,
        "Discharge_Capacity_Ah": capacity,
        "SOH_Nominal": soh_nominal,
        "SOH_Initial": soh_initial
    })

# Create DataFrame
df = pd.DataFrame(results)

if df.empty:
    raise ValueError("No discharge records extracted.")

# Data validation
if df.isna().any().any():
    raise ValueError("Missing values detected.")

if df["Discharge_Capacity_Ah"].duplicated().all():
    raise ValueError("Unexpected repeated capacity values.")

# Save CSV
OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False,
    float_format="%.8f"
)

# Print summary
print("=" * 65)
print("NASA B0005 CAPACITY SUMMARY")
print("=" * 65)

print("Battery:", "B0005")
print("Discharge cycles:", len(df))
print("First discharge capacity:",
      round(first_discharge_capacity, 5), "Ah")

print("Minimum capacity:",
      round(df["Discharge_Capacity_Ah"].min(), 5), "Ah")

print("Maximum capacity:",
      round(df["Discharge_Capacity_Ah"].max(), 5), "Ah")

print("Missing values:", int(df.isna().sum().sum()))

print("\nFIRST 5 ROWS")
print(df.head().to_string(index=False))

print("\nLAST 5 ROWS")
print(df.tail().to_string(index=False))

print("\nCSV saved to:", OUTPUT_FILE)
print("\nEXTRACTION COMPLETED")