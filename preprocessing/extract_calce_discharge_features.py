
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("datasets/CALCE")
OUTPUT_DIR = Path("outputs/calce")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATTERIES = {
    "CS2_35": "Channel_1-008",
    "CS2_36": "Channel_1-009",
    "CS2_37": "Channel_1-010",
    "CS2_38": "Channel_1-011",
}

DISCHARGE_STEP = 7

all_features = []

# --------------------------------------------------
# PROCESS EACH BATTERY
# --------------------------------------------------

for battery, sheet_name in BATTERIES.items():

    print(f"\nProcessing {battery}...")

    ready_file = DATA_DIR / f"{battery}_preprocessed_ready.csv"
    ready = pd.read_csv(ready_file, parse_dates=["Start", "End"])

    ready["File"] = ready["File"].astype(str)

    battery_features = []

    for workbook_name, cycles in ready.groupby("File"):

        workbook_path = DATA_DIR / battery / workbook_name

        if not workbook_path.exists():
            raise FileNotFoundError(workbook_path)

        df = pd.read_excel(
            workbook_path,
            sheet_name=sheet_name,
            usecols=[
                "Test_Time(s)",
                "Step_Index",
                "Cycle_Index",
                "Current(A)",
                "Voltage(V)",
                "Discharge_Energy(Wh)",
            ],
        )

        discharge = df[df["Step_Index"] == DISCHARGE_STEP].copy()

        # Process only cycles retained in the clean ready dataset
        allowed_cycles = set(cycles["Session_Cycle"])
        discharge = discharge[
            discharge["Cycle_Index"].isin(allowed_cycles)
        ]

        for cycle_number, group in discharge.groupby("Cycle_Index"):

            group = group.sort_values("Test_Time(s)")

            current = group["Current(A)"].dropna()
            voltage = group["Voltage(V)"].dropna()
            time_values = group["Test_Time(s)"].dropna()
            energy = group["Discharge_Energy(Wh)"].dropna()

            if len(current) == 0 or len(voltage) == 0:
                continue

            if len(time_values) < 2:
                continue

            if current.mean() >= 0:
                raise ValueError(
                    f"{battery} {workbook_name} cycle {cycle_number}: "
                    "Discharge current is not negative."
                )

            duration = time_values.max() - time_values.min()

            if duration <= 0:
                continue

            # Match cycle with cleaned capacity summary
            match = cycles[
                cycles["Session_Cycle"] == cycle_number
            ]

            if len(match) != 1:
                raise ValueError(
                    f"Expected one matching cycle for "
                    f"{battery}, {workbook_name}, cycle {cycle_number}"
                )

            metadata = match.iloc[0]

            feature_row = {
                "Battery_ID": battery,
                "Global_Cycle": int(metadata["Global_Cycle"]),
                "File": workbook_name,
                "Session_Cycle": int(cycle_number),

                # Voltage features
                "Voltage_Mean": voltage.mean(),
                "Voltage_Min": voltage.min(),
                "Voltage_Max": voltage.max(),
                "Voltage_Std": voltage.std(),
                "Voltage_Start": voltage.iloc[0],
                "Voltage_End": voltage.iloc[-1],
                "Voltage_Drop": voltage.iloc[0] - voltage.iloc[-1],

                # Current features
                "Current_Mean": current.mean(),
                "Current_Abs_Mean": current.abs().mean(),
                "Current_Min": current.min(),
                "Current_Max": current.max(),
                "Current_Std": current.std(),

                # Discharge features
                "Discharge_Duration_s": duration,
                "Sample_Count": len(group),

                # Energy feature
                "Discharge_Energy_Wh": (
                    energy.max() - energy.min()
                    if len(energy) > 0 else np.nan
                ),

                # Capacity and SOH targets
                "Discharge_Capacity_Ah": metadata[
                    "Discharge_Capacity_Ah"
                ],

                "SOH_Rated": (
                    metadata["Discharge_Capacity_Ah"] / 1.1
                ) * 100,

                "SOH_Initial": (
                    metadata["Discharge_Capacity_Ah"]
                    / ready["Discharge_Capacity_Ah"].iloc[0]
                ) * 100,
            }

            battery_features.append(feature_row)

    battery_df = pd.DataFrame(battery_features)

    battery_df = battery_df.sort_values(
        "Global_Cycle"
    ).reset_index(drop=True)

    # Verify cycle coverage
    if len(battery_df) != len(ready):
        raise ValueError(
            f"{battery}: Feature rows ({len(battery_df)}) "
            f"do not match ready rows ({len(ready)})."
        )

    if battery_df.duplicated(
        ["Battery_ID", "Global_Cycle"]
    ).any():
        raise ValueError(f"{battery}: Duplicate battery-cycle records.")

    individual_file = (
        OUTPUT_DIR / f"{battery}_discharge_features.csv"
    )

    battery_df.to_csv(individual_file, index=False)

    all_features.append(battery_df)

    print(
        f"{battery}: {len(battery_df)} cycles extracted successfully."
    )

# --------------------------------------------------
# CREATE MASTER FEATURE DATASET
# --------------------------------------------------

master = pd.concat(all_features, ignore_index=True)

master_file = (
    OUTPUT_DIR / "CALCE_master_discharge_features.csv"
)

master.to_csv(master_file, index=False)

print("\n========== EXTRACTION SUMMARY ==========")
print("Total batteries:", master["Battery_ID"].nunique())
print("Total cycles:", len(master))
print("Total features:", len(master.columns))
print("Missing values:", master.isna().sum().sum())
print(
    "Duplicate battery-cycle records:",
    master.duplicated(["Battery_ID", "Global_Cycle"]).sum()
)

print("\nBattery-wise cycle counts:")
print(master["Battery_ID"].value_counts().sort_index())

print("\nMaster dataset saved:", master_file)
print("\nCALCE feature extraction completed.")
