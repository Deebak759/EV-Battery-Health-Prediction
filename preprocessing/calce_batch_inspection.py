import pandas as pd
from pathlib import Path

folder = Path("datasets/CALCE/CS2_35")

for file in sorted(folder.glob("*.xlsx")):
    try:
        xls = pd.ExcelFile(file)
        sheets = [s for s in xls.sheet_names if s.startswith("Channel_")]

        for sheet in sheets:
            df = pd.read_excel(file, sheet_name=sheet)
            cycles = df["Cycle_Index"].nunique()
            steps = sorted(df["Step_Index"].dropna().unique())

            discharge = df[df["Step_Index"] == 7]
            print(
                f"{file.name} | {sheet} | "
                f"Rows: {len(df)} | Cycles: {cycles} | "
                f"Range: {df['Cycle_Index'].min()}-{df['Cycle_Index'].max()} | "
                f"Steps: {steps} | "
                f"Step 7 current: {discharge['Current(A)'].mean():.3f} A"
            )
    except Exception as e:
        print(f"ERROR: {file.name}: {e}")
