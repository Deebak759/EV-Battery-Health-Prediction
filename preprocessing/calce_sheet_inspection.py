
import pandas as pd
import os

folder = "datasets/CALCE/CS2_35"

for filename in os.listdir(folder):
    if filename.endswith(".xlsx"):
        file = os.path.join(folder, filename)

        print("\n" + "=" * 60)
        print("FILE:", filename)

        try:
            xls = pd.ExcelFile(file)
            print("SHEETS:", xls.sheet_names)

            for sheet in xls.sheet_names:
                print("\nSHEET:", sheet)

                df = pd.read_excel(
                    file,
                    sheet_name=sheet,
                    header=None,
                    nrows=15
                )

                print("SHAPE:", df.shape)
                print(df.to_string(index=False))

        except Exception as e:
            print("ERROR:", e)
