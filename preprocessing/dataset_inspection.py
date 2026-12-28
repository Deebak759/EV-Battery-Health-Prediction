
from pathlib import Path
import pandas as pd

BASE = Path(
    r"D:\college studeis\hacathons\AI skills\dataset"
)

folders = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]

for folder in folders:
    folder_path = BASE / folder
    files = sorted(folder_path.glob("*.xlsx"))

    if not files:
        print(f"\n{folder}: No Excel files found")
        continue

    file = files[0]

    print("\n" + "=" * 65)
    print("FOLDER:", folder)
    print("FILE:", file.name)

    # Third row contains likely column headings
    df = pd.read_excel(file, header=2)

    print("\nACTUAL COLUMNS:")
    print(df.columns.tolist())

    print("\nFIRST 5 DATA ROWS:")
    print(df.head().to_string())

    print("\nDATA SHAPE:", df.shape)

    print("\nMISSING VALUES:")
    print(df.isnull().sum().to_string())

print("\nCALCE ACTUAL DATA INSPECTION COMPLETED!")
