import pandas as pd
from pathlib import Path

folder = Path("datasets/CALCE/CS2_36")

targets = {
    "CS2_36_9_7_10.xlsx": 44,
    "CS2_36_10_04_10.xlsx": 8,
    "CS2_36_11_24_10.xlsx": 17,
}

for filename, target_cycle in targets.items():
    file = folder / filename
    df = pd.read_excel(file, sheet_name="Channel_1-009")
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])

    discharge = df[df["Step_Index"] == 7]

    print("\n" + "=" * 85)
    print(f"FILE: {filename}")
    print("Cycle | Capacity (Ah) | Duration | Rows")

    for cycle, group in discharge.groupby("Cycle_Index"):
        capacity = (
            group["Discharge_Capacity(Ah)"].max()
            - group["Discharge_Capacity(Ah)"].min()
        )
        duration = (
            group["Date_Time"].max()
            - group["Date_Time"].min()
        )

        if abs(cycle - target_cycle) <= 3:
            print(
                f"{cycle:5} | {capacity:13.4f} | "
                f"{str(duration):>12} | {len(group):4}"
            )

