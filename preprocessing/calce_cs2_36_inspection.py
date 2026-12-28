import pandas as pd
from pathlib import Path

folder = Path("datasets/CALCE/CS2_36")

for file in sorted(folder.glob("*.xlsx")):
    try:
        excel = pd.ExcelFile(file)
        print("\n" + "=" * 65)
        print("FILE:", file.name)
        print("SHEETS:", excel.sheet_names)

        for sheet in excel.sheet_names:
            if sheet.startswith("Channel"):
                df = pd.read_excel(file, sheet_name=sheet)

                print("Measurement sheet:", sheet)
                print("Shape:", df.shape)
                print("Columns:", list(df.columns))

                if "Step_Index" in df.columns:
                    print("Steps:", sorted(df["Step_Index"].dropna().unique()))

                if "Current(A)" in df.columns:
                    print("Average current by step:")
                    print(df.groupby("Step_Index")["Current(A)"].mean().round(3))

                break

    except Exception as e:
        print("ERROR:", file.name, e)
