import pandas as pd

source = "datasets/CALCE/CS2_35_cycle_summary_clean.csv"
output = "datasets/CALCE/CS2_35_preprocessed_ready.csv"

df = pd.read_csv(source)

df["Start"] = pd.to_datetime(df["Start"])
df["End"] = pd.to_datetime(df["End"])

df = df.sort_values(["Start", "End"]).reset_index(drop=True)

df.insert(0, "Global_Cycle", range(1, len(df) + 1))
df = df.rename(columns={"Cycle": "Session_Cycle"})

columns = [
    "Global_Cycle",
    "File",
    "Session_Cycle",
    "Start",
    "End",
    "Discharge_Capacity_Ah"
]

df = df[columns]

print("FINAL CALCE PREPARATION REPORT")
print("=" * 45)
print("Total records:", len(df))
print("Unique sessions:", df["File"].nunique())
print("Global cycle range:", df["Global_Cycle"].min(),
      "to", df["Global_Cycle"].max())
print("Chronological order:", df["Start"].is_monotonic_increasing)
print("Missing values:", df.isna().sum().sum())
print("Duplicate global cycles:", df["Global_Cycle"].duplicated().sum())

df.to_csv(output, index=False)

print("\nFirst 5 records:")
print(df.head().to_string(index=False))

print("\nLast 5 records:")
print(df.tail().to_string(index=False))

print("\nSaved:", output)
