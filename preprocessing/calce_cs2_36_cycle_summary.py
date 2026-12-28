import pandas as pd
from pathlib import Path

folder = Path("datasets/CALCE/CS2_36")
output = Path("datasets/CALCE")

# Exclude only the three identified partial discharge records.
exclude = {
    ("CS2_36_9_7_10.xlsx", 44),
    ("CS2_36_10_04_10.xlsx", 8),
    ("CS2_36_11_24_10.xlsx", 17),
}

records = []

for file in sorted(folder.glob("*.xlsx")):
    df = pd.read_excel(file, sheet_name="Channel_1-009")
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])

    discharge = df[df["Step_Index"] == 7]

    for cycle, group in discharge.groupby("Cycle_Index"):
        capacity = (
            group["Discharge_Capacity(Ah)"].max()
            - group["Discharge_Capacity(Ah)"].min()
        )

        records.append({
            "File": file.name,
            "Cycle": int(cycle),
            "Start": group["Date_Time"].min(),
            "End": group["Date_Time"].max(),
            "Discharge_Capacity_Ah": capacity,
        })

summary = pd.DataFrame(records)
summary = summary.sort_values(["Start", "File", "Cycle"]).reset_index(drop=True)

raw_path = output / "CS2_36_cycle_summary.csv"
summary.to_csv(raw_path, index=False)

clean = summary[
    ~summary.apply(
        lambda row: (row["File"], int(row["Cycle"])) in exclude,
        axis=1
    )
].copy()

clean = clean.sort_values(["Start", "File", "Cycle"]).reset_index(drop=True)

clean_path = output / "CS2_36_cycle_summary_clean.csv"
clean.to_csv(clean_path, index=False)

print("=" * 65)
print("CS2_36 CYCLE SUMMARY")
print("=" * 65)
print(f"Raw records:       {len(summary)}")
print(f"Excluded records:  {len(summary) - len(clean)}")
print(f"Clean records:     {len(clean)}")
print(f"Unique files:      {clean['File'].nunique()}")
print(f"Missing values:    {clean.isna().sum().sum()}")
print(f"Raw saved:         {raw_path}")
print(f"Clean saved:       {clean_path}")
print("\nExcluded records:")
print(summary[
    summary.apply(
        lambda row: (row["File"], int(row["Cycle"])) in exclude,
        axis=1
    )
].to_string(index=False))
