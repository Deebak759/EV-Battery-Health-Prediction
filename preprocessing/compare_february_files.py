import pandas as pd
from pathlib import Path

folder = Path("datasets/CALCE/CS2_35")

file1 = folder / "CS2_35_2_10_11.xlsx"
file2 = folder / "CS2_35_2_4_11.xlsx"

df1 = pd.read_excel(file1, sheet_name="Channel_1-008")
df2 = pd.read_excel(file2, sheet_name="Channel_1-008")

print("File 1 shape:", df1.shape)
print("File 2 shape:", df2.shape)
print("Same columns:", df1.columns.equals(df2.columns))
print("Measurement data identical:", df1.equals(df2))

if df1.shape == df2.shape and df1.columns.equals(df2.columns):
    differences = df1.compare(df2)
    print("Different cells:", differences.size)
    print("\nFirst differences:")
    print(differences.head(10).to_string())
else:
    print("The files have different structures.")

