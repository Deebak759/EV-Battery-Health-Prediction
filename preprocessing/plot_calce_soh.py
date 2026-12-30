
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

# File paths
INPUT_FILE = Path("outputs/calce/CALCE_master_SOH.csv")
PLOT_DIR = Path("outputs/calce/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Load master dataset
df = pd.read_csv(INPUT_FILE)

batteries = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]

# Consistent plotting function
def create_plot(y_column, y_label, title, filename):
    plt.figure(figsize=(12, 7))

    for battery in batteries:
        battery_data = (
            df[df["Battery_ID"] == battery]
            .sort_values("Global_Cycle")
        )

        plt.plot(
            battery_data["Global_Cycle"],
            battery_data[y_column],
            label=battery,
            linewidth=1.8
        )

    plt.xlabel("Global Cycle Number", fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(title="Battery")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_file = PLOT_DIR / filename
    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Saved: {output_file}")


# Plot 1: Capacity degradation
create_plot(
    "Discharge_Capacity_Ah",
    "Discharge Capacity (Ah)",
    "CALCE Battery Capacity Degradation",
    "CALCE_capacity_degradation.png"
)

# Plot 2: Rated SOH
create_plot(
    "SOH_Rated",
    "State of Health (%)",
    "CALCE SOH Degradation (Rated Capacity)",
    "CALCE_soh_rated.png"
)

# Plot 3: Initial SOH
create_plot(
    "SOH_Initial",
    "State of Health (%)",
    "CALCE SOH Degradation (Initial Capacity)",
    "CALCE_soh_initial.png"
)

print("\nCALCE plotting completed successfully.")
print(f"Plots directory: {PLOT_DIR}")
