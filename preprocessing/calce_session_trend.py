import pandas as pd

path = "datasets/CALCE/CS2_35_cycle_summary_clean.csv"
df = pd.read_csv(path)
df["Start"] = pd.to_datetime(df["Start"])

print("SESSION-WISE CAPACITY TREND")
print("=" * 75)

for filename, group in df.groupby("File"):
    group = group.sort_values("Cycle")
    capacity = group["Discharge_Capacity_Ah"]

    increases = (capacity.diff() > 0.03).sum()

    print(
        f"{filename:28} | "
        f"Cycles: {len(group):2} | "
        f"First: {capacity.iloc[0]:.4f} Ah | "
        f"Last: {capacity.iloc[-1]:.4f} Ah | "
        f"Increases > 0.03 Ah: {increases}"
    )

print("\nTotal sessions:", df["File"].nunique())
print("Total cycles:", len(df))
