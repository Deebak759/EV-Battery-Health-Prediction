import pandas as pd

file = "datasets/CALCE/CS2_35_cycle_summary_clean.csv"
df = pd.read_csv(file)

capacity = df["Discharge_Capacity_Ah"]

print("CALCE CS2_35 CAPACITY QUALITY REPORT")
print("=" * 45)

print("\nCapacity statistics:")
print(capacity.describe().round(4))

print("\nZero or negative capacities:", (capacity <= 0).sum())
print("Capacities above 1.5 Ah:", (capacity > 1.5).sum())
print("Duplicate cycle records:", df.duplicated(
    subset=["File", "Cycle"]
).sum())

print("\nLowest 5 capacities:")
print(df.nsmallest(5, "Discharge_Capacity_Ah")[
    ["File", "Cycle", "Discharge_Capacity_Ah"]
].to_string(index=False))

print("\nHighest 5 capacities:")
print(df.nlargest(5, "Discharge_Capacity_Ah")[
    ["File", "Cycle", "Discharge_Capacity_Ah"]
].to_string(index=False))

print("\nMissing values:", df.isna().sum().sum())
