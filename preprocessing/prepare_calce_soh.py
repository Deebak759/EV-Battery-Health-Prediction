
import pandas as pd
from pathlib import Path

# Project paths
DATA_DIR = Path("datasets/CALCE")
OUTPUT_DIR = Path("outputs/calce")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Published rated capacity used for the CALCE CS2 cells
RATED_CAPACITY_AH = 1.1

batteries = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]
all_data = []

for battery in batteries:
    source = DATA_DIR / f"{battery}_preprocessed_ready.csv"

    if not source.exists():
        raise FileNotFoundError(f"Missing input file: {source}")

    df = pd.read_csv(source, parse_dates=["Start", "End"])

    required_columns = [
        "Global_Cycle",
        "File",
        "Session_Cycle",
        "Start",
        "End",
        "Discharge_Capacity_Ah",
    ]

    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{battery}: Missing columns: {sorted(missing)}")

    df = df.sort_values("Global_Cycle").reset_index(drop=True)

    if df.empty:
        raise ValueError(f"{battery}: Input file is empty.")

    if df["Discharge_Capacity_Ah"].isna().any():
        raise ValueError(f"{battery}: Missing discharge capacity values.")

    if (df["Discharge_Capacity_Ah"] <= 0).any():
        raise ValueError(f"{battery}: Non-positive discharge capacity found.")

    initial_capacity = df["Discharge_Capacity_Ah"].iloc[0]

    df.insert(0, "Battery_ID", battery)

    # State of Health relative to rated capacity
    df["SOH_Rated"] = (
        df["Discharge_Capacity_Ah"] / RATED_CAPACITY_AH
    ) * 100

    # State of Health relative to initial measured capacity
    df["SOH_Initial"] = (
        df["Discharge_Capacity_Ah"] / initial_capacity
    ) * 100

    # Save individual battery output
    output_file = OUTPUT_DIR / f"{battery}_soh.csv"
    df.to_csv(output_file, index=False)

    all_data.append(df)

    print(
        f"{battery}: rows={len(df)}, "
        f"initial_capacity={initial_capacity:.4f} Ah, "
        f"final_capacity={df['Discharge_Capacity_Ah'].iloc[-1]:.4f} Ah, "
        f"final_rated_soh={df['SOH_Rated'].iloc[-1]:.2f}%, "
        f"final_initial_soh={df['SOH_Initial'].iloc[-1]:.2f}%"
    )

# Combine all four batteries
master = pd.concat(all_data, ignore_index=True)

master_file = OUTPUT_DIR / "CALCE_master_SOH.csv"
master.to_csv(master_file, index=False)

print("\nCALCE SOH processing completed.")
print(f"Total rows: {len(master)}")
print(f"Total columns: {len(master.columns)}")
print(f"Missing values: {master.isna().sum().sum()}")
print(f"Output: {master_file}")
