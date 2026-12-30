import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("datasets/CALCE")
OUTPUT_DIR = Path("outputs/calce")

BATTERIES = {
    "CS2_35": "Channel_1-008",
    "CS2_36": "Channel_1-009",
    "CS2_37": "Channel_1-010",
    "CS2_38": "Channel_1-011",
}

results = []

print("\n========== CALCE ENERGY VALIDATION ==========")

for battery, sheet_name in BATTERIES.items():

    print(f"\nChecking {battery}...")

    features = pd.read_csv(
        OUTPUT_DIR / f"{battery}_discharge_features.csv"
    )

    ready = pd.read_csv(
        DATA_DIR / f"{battery}_preprocessed_ready.csv"
    )

    for workbook_name, cycles in ready.groupby("File"):

        workbook = DATA_DIR / battery / workbook_name

        raw = pd.read_excel(
            workbook,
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

        raw = raw[raw["Step_Index"] == 7]

        for _, metadata in cycles.iterrows():

            cycle_number = metadata["Session_Cycle"]

            group = raw[
                raw["Cycle_Index"] == cycle_number
            ].copy()

            group = group.sort_values("Test_Time(s)")

            if len(group) < 2:
                continue

            time = group["Test_Time(s)"].to_numpy()
            voltage = group["Voltage(V)"].to_numpy()
            current = group["Current(A)"].to_numpy()
            energy = group["Discharge_Energy(Wh)"].to_numpy()

            valid = (
                np.isfinite(time)
                & np.isfinite(voltage)
                & np.isfinite(current)
            )

            time = time[valid]
            voltage = voltage[valid]
            current = current[valid]

            if len(time) < 2:
                continue

            # Independently integrate electrical power over time.
            elapsed_hours = np.diff(time) / 3600

            power = voltage * np.abs(current)

            calculated_energy = np.sum(
                (power[:-1] + power[1:]) / 2
                * elapsed_hours
            )

            valid_energy = energy[np.isfinite(energy)]

            if len(valid_energy) > 0:
                raw_energy_range = (
                    valid_energy.max() - valid_energy.min()
                )
                raw_energy_start = valid_energy[0]
                raw_energy_end = valid_energy[-1]
            else:
                raw_energy_range = np.nan
                raw_energy_start = np.nan
                raw_energy_end = np.nan

            extracted = features[
                (features["File"] == workbook_name)
                & (features["Session_Cycle"] == cycle_number)
            ]

            if len(extracted) != 1:
                raise ValueError(
                    f"Feature matching problem: {battery}, "
                    f"{workbook_name}, cycle {cycle_number}"
                )

            extracted_energy = extracted.iloc[0][
                "Discharge_Energy_Wh"
            ]

            results.append({
                "Battery_ID": battery,
                "File": workbook_name,
                "Session_Cycle": cycle_number,
                "Raw_Sample_Count": len(group),
                "Raw_Energy_First_Wh": raw_energy_start,
                "Raw_Energy_Last_Wh": raw_energy_end,
                "Raw_Energy_Range_Wh": raw_energy_range,
                "Integrated_Energy_Wh": calculated_energy,
                "Extracted_Energy_Wh": extracted_energy,
                "Energy_Direction_Increases": (
                    raw_energy_end >= raw_energy_start
                    if np.isfinite(raw_energy_start)
                    and np.isfinite(raw_energy_end)
                    else False
                ),
            })

result = pd.DataFrame(results)

result["Energy_Difference_Wh"] = (
    result["Extracted_Energy_Wh"]
    - result["Integrated_Energy_Wh"]
)

result["Energy_Relative_Error_Percent"] = (
    result["Energy_Difference_Wh"].abs()
    / result["Integrated_Energy_Wh"].replace(0, np.nan)
) * 100

output_file = OUTPUT_DIR / "CALCE_energy_validation.csv"
result.to_csv(output_file, index=False)

print("\n========== VALIDATION SUMMARY ==========")
print("Validated cycles:", len(result))
print(
    "Energy direction increasing:",
    result["Energy_Direction_Increases"].mean() * 100,
    "%"
)

print("\nRaw energy range statistics:")
print(
    result["Raw_Energy_Range_Wh"]
    .describe()
    .round(4)
)

print("\nIntegrated energy statistics:")
print(
    result["Integrated_Energy_Wh"]
    .describe()
    .round(4)
)

print("\nExtracted vs integrated energy relative error:")
print(
    result["Energy_Relative_Error_Percent"]
    .describe()
    .round(4)
)

print("\nResults saved:", output_file)
print("\nEnergy validation completed.")