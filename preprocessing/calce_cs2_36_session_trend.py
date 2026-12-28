import pandas as pd
from pathlib import Path

path = Path("datasets/CALCE/CS2_36_cycle_summary_clean.csv")
df = pd.read_csv(path, parse_dates=["Start", "End"])

print("=" * 90)
print("CS2_36 SESSION CAPACITY TREND REVIEW")
print("=" * 90)

session = (
    df.sort_values(["Start", "Cycle"])
      .groupby("File")
      .agg(
          Start=("Start", "min"),
          End=("End", "max"),
          Cycles=("Cycle", "count"),
          First_Capacity=("Discharge_Capacity_Ah", "first"),
          Last_Capacity=("Discharge_Capacity_Ah", "last"),
          Mean_Capacity=("Discharge_Capacity_Ah", "mean"),
          Min_Capacity=("Discharge_Capacity_Ah", "min"),
          Max_Capacity=("Discharge_Capacity_Ah", "max"),
      )
      .reset_index()
      .sort_values("Start")
)

session["Change_Ah"] = (
    session["Last_Capacity"] - session["First_Capacity"]
)

print(session.round(4).to_string(index=False))

print("\n" + "=" * 90)
print("SESSIONS WITH CAPACITY INCREASE ABOVE 0.03 Ah")
print("=" * 90)

increases = session[session["Change_Ah"] > 0.03]

if increases.empty:
    print("None")
else:
    print(increases[
        ["File", "Cycles", "First_Capacity", "Last_Capacity", "Change_Ah"]
    ].round(4).to_string(index=False))

print("\nTREND REVIEW COMPLETE")
