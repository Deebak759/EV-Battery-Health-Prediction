import pandas as pd

source = "datasets/CALCE/CS2_35_cycle_summary.csv"
output = "datasets/CALCE/CS2_35_cycle_summary_clean.csv"

df = pd.read_csv(source)

duplicate_file = "CS2_35_2_10_11.xlsx"

clean = df[df["File"] != duplicate_file].copy()
clean = clean.sort_values(["Start", "Cycle"]).reset_index(drop=True)

clean.to_csv(output, index=False)

print("Original cycle records:", len(df))
print("Duplicate records excluded:", len(df) - len(clean))
print("Clean cycle records:", len(clean))
print("Unique source files:", clean["File"].nunique())
print("Missing values:", clean.isna().sum().sum())

print("\nFirst 5 records:")
print(clean.head().to_string(index=False))

print("\nLast 5 records:")
print(clean.tail().to_string(index=False))

print("\nSaved:", output)
