
import pandas as pd
from scipy.io import loadmat
from pathlib import Path
from datetime import datetime

# File paths
source = Path("datasets/NASA/B0007.mat")
output = Path("outputs/nasa/B0007_capacity_summary.csv")

# Battery specifications
battery_id = "B0007"
nominal_capacity = 2.0
eol_capacity = 1.4

# Load NASA MAT file
mat = loadmat(source)
cycles = mat[battery_id][0, 0]["cycle"][0]

records = []
discharge_cycle = 0

for record_index, cycle in enumerate(cycles):

    cycle_type = str(cycle["type"][0])

    if cycle_type != "discharge":
        continue

    discharge_cycle += 1

    data = cycle["data"][0, 0]

    capacity = float(data["Capacity"][0, 0])

    time_values = cycle["time"][0]

    timestamp = datetime(
        int(time_values[0]),
        int(time_values[1]),
        int(time_values[2]),
        int(time_values[3]),
        int(time_values[4]),
        int(time_values[5])
    )

    ambient_temperature = float(
        cycle["ambient_temperature"][0][0]
    )

    records.append({
        "Battery_ID": battery_id,
        "Cycle_Number": discharge_cycle,
        "Record_Index": record_index,
        "Timestamp": timestamp,
        "Ambient_Temperature_C": ambient_temperature,
        "Discharge_Capacity_Ah": capacity,
        "SOH_Nominal": capacity / nominal_capacity * 100,
        "SOH_Initial": None
    })

df = pd.DataFrame(records)

# Calculate SOH relative to the first measured discharge
initial_capacity = df["Discharge_Capacity_Ah"].iloc[0]
df["SOH_Initial"] = (
    df["Discharge_Capacity_Ah"] / initial_capacity * 100
)

# Create output directory if needed
output.parent.mkdir(parents=True, exist_ok=True)

# Save CSV
df.to_csv(output, index=False)

print("=" * 55)
print("B0007 CAPACITY SUMMARY CREATED")
print("=" * 55)
print("Output:", output)
print("Discharge cycles:", len(df))
print("Initial capacity:", initial_capacity)
print("Minimum capacity:", df["Discharge_Capacity_Ah"].min())
print("Maximum capacity:", df["Discharge_Capacity_Ah"].max())
print("Nominal capacity:", nominal_capacity)
print("EOL reference:", eol_capacity)
print("Duplicate cycles:", df["Cycle_Number"].duplicated().sum())
print("Duplicate record indices:", df["Record_Index"].duplicated().sum())
print("Missing values:", df.isnull().sum().sum())
print("\nFirst 5 records:")
print(df.head().to_string(index=False))
print("\nLast 5 records:")
print(df.tail().to_string(index=False))
