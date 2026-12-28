import pandas as pd
from pathlib import Path

path = Path("datasets/CALCE/CS2_36_preprocessed_ready.csv")

expected_columns = [
    "Global_Cycle",
    "File",
    "Session_Cycle",
    "Start",
    "End",
    "Discharge_Capacity_Ah",
]

print("=" * 65)
print("CS2_36 FINAL VALIDATION")
print("=" * 65)

assert path.exists(), "ERROR: Final CSV does not exist."

df = pd.read_csv(path, parse_dates=["Start", "End"])

checks = {
    "Correct columns": df.columns.tolist() == expected_columns,
    "Expected 970 records": len(df) == 970,
    "26 unique sessions": df["File"].nunique() == 26,
    "No missing values": df.isna().sum().sum() == 0,
    "No duplicate Global_Cycle": not df["Global_Cycle"].duplicated().any(),
    "Global_Cycle runs 1-970": df["Global_Cycle"].tolist() == list(range(1, 971)),
    "Chronological order": df["Start"].is_monotonic_increasing,
    "Positive capacities": (df["Discharge_Capacity_Ah"] > 0).all(),
    "End after Start": (df["End"] >= df["Start"]).all(),
}

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")

print(f"\nFile size: {path.stat().st_size:,} bytes")

if all(checks.values()):
    print("\nALL VALIDATION CHECKS PASSED")
else:
    raise SystemExit("\nVALIDATION FAILED - DO NOT COMMIT YET")
