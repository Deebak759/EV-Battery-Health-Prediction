import pandas as pd
from pathlib import Path

path = Path("datasets/CALCE/CS2_36_cycle_summary_clean.csv")
df = pd.read_csv(path, parse_dates=["Start", "End"])

capacity = df["Discharge_Capacity_Ah"]

print("=" * 65)
print("CS2_36 CLEAN DATA QUALITY CHECK")
print("=" * 65)

print(f"Records:                  {len(df)}")
print(f"Unique source files:      {df['File'].nunique()}")
print(f"Missing values:           {df.isna().sum().sum()}")
print(f"Zero/negative capacity:   {(capacity <= 0).sum()}")
print(f"Capacity above 1.5 Ah:    {(capacity > 1.5).sum()}")
print(f"Duplicate File/Cycle:     {df.duplicated(['File', 'Cycle']).sum()}")
print(f"End before Start:         {(df['End'] < df['Start']).sum()}")
print(f"Chronological order:      {df['Start'].is_monotonic_increasing}")

print("\nCAPACITY STATISTICS")
print(capacity.describe().round(4).to_string())

print("\nRECORDS PER FILE")
print(df.groupby("File").size().to_string())

print("\nQUALITY CHECK COMPLETE")
