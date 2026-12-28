import pandas as pd
from pathlib import Path

folder = Path("datasets/CALCE/CS2_36")

print("LOW-CAPACITY CYCLE INSPECTION")
print("=" * 100)

for file in sorted(folder.glob("*.xlsx")):
    df = pd.read_excel(file, sheet_name="Channel_1-009")
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])

    discharge = df[df["Step_Index"] == 7]

    for cycle, group in discharge.groupby("Cycle_Index"):
        capacity = (
            group["Discharge_Capacity(Ah)"].max()
            - group["Discharge_Capacity(Ah)"].min()
        )

        if capacity < 0.5:
            duration = (
                group["Date_Time"].max() -
                group["Date_Time"].min()
            )

            print(
                f"{file.name:27} | Cycle {cycle:2} | "
                f"Capacity: {capacity:.4f} Ah | "
                f"Duration: {duration} | "
                f"Rows: {len(group)}"
            )

    all_cycles = set(df["Cycle_Index"].dropna().unique())
    discharge_cycles = set(discharge["Cycle_Index"].dropna().unique())
    missing = sorted(all_cycles - discharge_cycles)

    if missing:
        print(f"\n{file.name} - Cycles without Step 7: {missing}")

print("\nINSPECTION COMPLETE")
