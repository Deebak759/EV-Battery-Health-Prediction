import pandas as pd
from pathlib import Path

folder = Path("datasets/CALCE/CS2_36")

print("CS2_36 BATCH INSPECTION")
print("=" * 110)

for file in sorted(folder.glob("*.xlsx")):
    try:
        df = pd.read_excel(file, sheet_name="Channel_1-009")
        df["Date_Time"] = pd.to_datetime(df["Date_Time"])

        discharge = df[df["Step_Index"] == 7]

        print(
            f"{file.name:27} | "
            f"Rows: {len(df):6} | "
            f"Cycles: {df['Cycle_Index'].nunique():2} | "
            f"Step 7 rows: {len(discharge):5} | "
            f"Avg current: {discharge['Current(A)'].mean():7.3f} A | "
            f"Start: {df['Date_Time'].min()} | "
            f"End: {df['Date_Time'].max()}"
        )

    except Exception as e:
        print("ERROR:", file.name, e)

