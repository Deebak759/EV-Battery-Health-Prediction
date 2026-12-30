import pandas as pd
import numpy as np
from pathlib import Path

DATA_FILE = Path("outputs/calce/CALCE_master_discharge_features.csv")
OUTPUT_DIR = Path("outputs/calce")

df = pd.read_csv(DATA_FILE)

print("\n========== CALCE FEATURE AUDIT ==========")

# 1. Dataset structure
print("\n1. Dataset structure")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Missing values:", df.isna().sum().sum())
print(
    "Duplicate battery-cycle records:",
    df.duplicated(["Battery_ID", "Global_Cycle"]).sum()
)

# 2. Battery-wise counts
print("\n2. Battery-wise cycle counts")
print(df.groupby("Battery_ID").size())

# 3. Numeric feature statistics
numeric = df.select_dtypes(include=np.number)

print("\n3. Numeric feature ranges")
print(numeric.describe().T[
    ["min", "mean", "max"]
].round(4))

# 4. Physical validity checks
print("\n4. Physical validity checks")

checks = {
    "Non-negative voltage": (df["Voltage_Min"] >= 0).all(),
    "Voltage min <= max": (
        df["Voltage_Min"] <= df["Voltage_Max"]
    ).all(),
    "Negative discharge current mean": (
        df["Current_Mean"] < 0
    ).all(),
    "Non-negative discharge duration": (
        df["Discharge_Duration_s"] > 0
    ).all(),
    "Positive sample count": (
        df["Sample_Count"] > 0
    ).all(),
    "Non-negative voltage drop": (
        df["Voltage_Drop"] >= 0
    ).all(),
    "Positive discharge capacity": (
        df["Discharge_Capacity_Ah"] > 0
    ).all(),
    "Positive discharge energy": (
        df["Discharge_Energy_Wh"] > 0
    ).all(),
}

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'CHECK'}")

# 5. SOH calculation validation
expected_rated = df["Discharge_Capacity_Ah"] / 1.1 * 100

rated_errors = np.abs(
    df["SOH_Rated"] - expected_rated
).max()

print("\n5. SOH validation")
print("Maximum rated SOH calculation error:", rated_errors)

initial_errors = []

for battery, group in df.groupby("Battery_ID"):
    group = group.sort_values("Global_Cycle")

    expected_initial = (
        group["Discharge_Capacity_Ah"]
        / group["Discharge_Capacity_Ah"].iloc[0]
    ) * 100

    error = np.abs(
        group["SOH_Initial"].to_numpy()
        - expected_initial.to_numpy()
    ).max()

    initial_errors.append(error)

print(
    "Maximum initial SOH calculation error:",
    max(initial_errors)
)

# 6. Energy and feature correlations
print("\n6. Energy feature statistics")
print(
    df.groupby("Battery_ID")["Discharge_Energy_Wh"]
    .agg(["min", "mean", "max"])
    .round(4)
)

print("\n7. Feature correlation with discharge capacity")
print(
    df[numeric.columns]
    .corr(numeric_only=True)["Discharge_Capacity_Ah"]
    .sort_values(ascending=False)
    .round(3)
)

# 8. Save audit summary
audit = pd.DataFrame({
    "Check": list(checks.keys()),
    "Passed": list(checks.values())
})

audit_file = OUTPUT_DIR / "CALCE_feature_audit.csv"
audit.to_csv(audit_file, index=False)

print("\nAudit summary saved:", audit_file)
print("\nFeature audit completed.")