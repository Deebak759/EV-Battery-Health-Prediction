
import pandas as pd
from pathlib import Path

CELLS = ["CS2_37", "CS2_38"]

for cell in CELLS:

    source = Path("datasets/CALCE") / f"{cell}_cycle_summary_clean.csv"
    destination = Path("datasets/CALCE") / f"{cell}_preprocessed_ready.csv"

    df = pd.read_csv(source, parse_dates=["Start", "End"])

    df = df.sort_values(
        ["Start", "File", "Cycle"]
    ).reset_index(drop=True)

    final = pd.DataFrame({
        "Global_Cycle": range(1, len(df) + 1),
        "File": df["File"],
        "Session_Cycle": df["Cycle"],
        "Start": df["Start"],
        "End": df["End"],
        "Discharge_Capacity_Ah": df["Discharge_Capacity_Ah"],
    })

    final.to_csv(destination, index=False)

    print("=" * 65)
    print(f"{cell} FINAL FILE CREATED")
    print("=" * 65)
    print(f"File: {destination}")
    print(f"Records: {len(final)}")
    print(f"Unique sessions: {final['File'].nunique()}")
    print(f"First Global_Cycle: {final['Global_Cycle'].min()}")
    print(f"Last Global_Cycle: {final['Global_Cycle'].max()}")
    print(f"Missing values: {final.isna().sum().sum()}")
    print(f"Duplicate Global_Cycle: {final['Global_Cycle'].duplicated().sum()}")
    print(f"Chronological order: {final['Start'].is_monotonic_increasing}")

    print("\nCOLUMNS:")
    print(final.columns.tolist())

    print("\nFIRST 5 RECORDS:")
    print(final.head().to_string(index=False))

    print("\nLAST 5 RECORDS:")
    print(final.tail().to_string(index=False))
