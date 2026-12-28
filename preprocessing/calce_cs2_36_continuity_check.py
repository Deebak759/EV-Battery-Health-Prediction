import pandas as pd
from pathlib import Path

folder = Path("datasets/CALCE/CS2_36")
records = []

print("CS2_36 CONTINUITY CHECK")
print("=" * 100)

for file in sorted(folder.glob("*.xlsx")):
    try:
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
                "Cycle": cycle,
                "Start": group["Date_Time"].min(),
                "End": group["Date_Time"].max(),
                "Capacity_Ah": capacity
            })

        print(
            f"{file.name:27} | "
            f"Start: {df['Date_Time'].min()} | "
            f"End: {df['Date_Time'].max()} | "
            f"Cycles: {df['Cycle_Index'].nunique()} | "
            f"Capacity range: "
            f"{discharge['Discharge_Capacity(Ah)'].min():.3f} - "
            f"{discharge['Discharge_Capacity(Ah)'].max():.3f} Ah"
        )

    except Exception as e:
        print("ERROR:", file.name, e)

result = pd.DataFrame(records)

print("\nCYCLE SUMMARY")
print("Total discharge cycle records:", len(result))
print("Missing capacity values:", result["Capacity_Ah"].isna().sum())
print("Zero or negative capacities:", (result["Capacity_Ah"] <= 0).sum())

