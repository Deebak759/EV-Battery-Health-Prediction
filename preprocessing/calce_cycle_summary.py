import pandas as pd
from pathlib import Path
import hashlib

folder = Path("datasets/CALCE/CS2_35")
results = []

for file in folder.glob("*.xlsx"):
    df = pd.read_excel(file, sheet_name="Channel_1-008")
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])

    discharge = df[df["Step_Index"] == 7]

    for cycle, group in discharge.groupby("Cycle_Index"):
        capacity = (
            group["Discharge_Capacity(Ah)"].max()
            - group["Discharge_Capacity(Ah)"].min()
        )

        results.append({
            "File": file.name,
            "Cycle": cycle,
            "Start": group["Date_Time"].min(),
            "End": group["Date_Time"].max(),
            "Discharge_Capacity_Ah": capacity
        })

    print(f"Processed: {file.name}")

summary = pd.DataFrame(results).sort_values(["Start", "Cycle"])
summary.to_csv("datasets/CALCE/CS2_35_cycle_summary.csv", index=False)

file1 = folder / "CS2_35_2_10_11.xlsx"
file2 = folder / "CS2_35_2_4_11.xlsx"

if file1.exists() and file2.exists():
    hash1 = hashlib.sha256(file1.read_bytes()).hexdigest()
    hash2 = hashlib.sha256(file2.read_bytes()).hexdigest()
    print("\nFebruary files identical:", hash1 == hash2)

print("\nTotal extracted cycle records:", len(summary))
print("\nFirst 10 chronological records:")
print(summary.head(10).to_string(index=False))
print("\nLast 10 chronological records:")
print(summary.tail(10).to_string(index=False))
print("\nSaved: datasets/CALCE/CS2_35_cycle_summary.csv")
