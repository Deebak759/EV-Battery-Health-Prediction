
import pandas as pd
import matplotlib

# Use a non-interactive backend so plots save without opening windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

# File paths
input_file = Path("outputs/nasa/NASA_master_discharge_features.csv")
output_folder = Path("outputs/nasa/plots")
output_folder.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(input_file)
df = df.sort_values(["Battery_ID", "Cycle_Number"])

print("NASA Degradation Analysis")
print("=" * 50)
print("Dataset shape:", df.shape)

print("\nBattery counts:")
print(df["Battery_ID"].value_counts().sort_index())

batteries = df["Battery_ID"].unique()

# Plot 1: Capacity degradation
plt.figure(figsize=(10, 6))

for battery in batteries:
    data = df[df["Battery_ID"] == battery]
    plt.plot(
        data["Cycle_Number"],
        data["Discharge_Capacity_Ah"],
        label=battery
    )

plt.xlabel("Cycle Number")
plt.ylabel("Discharge Capacity (Ah)")
plt.title("NASA Battery Discharge Capacity Degradation")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_folder / "NASA_capacity_degradation.png", dpi=300)
plt.close()

print("\n1. Capacity degradation plot saved.")

# Plot 2: Nominal SOH degradation
plt.figure(figsize=(10, 6))

for battery in batteries:
    data = df[df["Battery_ID"] == battery]
    plt.plot(
        data["Cycle_Number"],
        data["SOH_Nominal"],
        label=battery
    )

plt.axhline(y=70, linestyle="--", label="70% SOH reference")
plt.xlabel("Cycle Number")
plt.ylabel("SOH (%)")
plt.title("NASA Battery State of Health Degradation")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_folder / "NASA_soh_degradation.png", dpi=300)
plt.close()

print("2. Nominal SOH degradation plot saved.")

# Plot 3: Initial-relative SOH
plt.figure(figsize=(10, 6))

for battery in batteries:
    data = df[df["Battery_ID"] == battery]
    plt.plot(
        data["Cycle_Number"],
        data["SOH_Initial"],
        label=battery
    )

plt.xlabel("Cycle Number")
plt.ylabel("Initial-relative SOH (%)")
plt.title("NASA Battery Initial-relative SOH Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_folder / "NASA_initial_soh_comparison.png", dpi=300)
plt.close()

print("3. Initial-relative SOH plot saved.")

print("\n" + "=" * 50)
print("ALL THREE PLOTS SAVED SUCCESSFULLY!")
print("Output folder:", output_folder)
print("=" * 50)
