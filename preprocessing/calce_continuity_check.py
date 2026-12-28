import pandas as pd
from pathlib import Path

folder = Path("datasets/CALCE/CS2_35")

for file in sorted(folder.glob("*.xlsx")):
    try:
        df = pd.read_excel(file, sheet_name="Channel_1-008")
        df["Date_Time"] = pd.to_datetime(df["Date_Time"])

        print(
            f"{file.name} | "
            f"Start: {df['Date_Time'].min()} | "
            f"End: {df['Date_Time'].max()} | "
            f"Cycles: {df['Cycle_Index'].nunique()} | "
            f"Capacity: {df['Discharge_Capacity(Ah)'].min():.3f} - "
            f"{df['Discharge_Capacity(Ah)'].max():.3f} Ah"
        )
    except Exception as e:
        print(f"ERROR: {file.name}: {e}")
