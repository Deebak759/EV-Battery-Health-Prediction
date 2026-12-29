
import pandas as pd
from pathlib import Path

BASE = Path("datasets/CALCE")

CONFIG = {
    "CS2_37": {
        "sheet": "Channel_1-010",
        "raw_output": BASE / "CS2_37_cycle_summary.csv",
        "clean_output": BASE / "CS2_37_cycle_summary_clean.csv",
    },
    "CS2_38": {
        "sheet": "Channel_1-011",
        "raw_output": BASE / "CS2_38_cycle_summary.csv",
        "clean_output": BASE / "CS2_38_cycle_summary_clean.csv",
    },
}

# Only evidence-based exclusions identified during inspection.
EXCLUSIONS = {
    "CS2_37": {
        ("CS2_37_9_7_10.xlsx", 45):
            "Incomplete final discharge: short duration and did not reach cutoff voltage.",
    },
    "CS2_38": {
        ("CS2_38_9_7_10.xlsx", 43):
            "Incomplete final discharge: short duration and did not reach cutoff voltage.",
        ("CS2_38_2_10_11.xlsx", None):
            "Duplicate worksheet: identical to CS2_38_2_4_11.xlsx.",
        ("CS2_38_12_23_10.xlsx", 26):
            "Incomplete discharge: short duration and did not reach cutoff voltage.",
    },
}

all_exclusions = []

for cell, settings in CONFIG.items():

    folder = BASE / cell
    records = []

    print("\n" + "=" * 75)
    print(f"PROCESSING {cell}")
    print("=" * 75)

    for file in sorted(folder.glob("*.xlsx")):

        

        df = pd.read_excel(
            file,
            sheet_name=settings["sheet"]
        )

        df["Date_Time"] = pd.to_datetime(df["Date_Time"])

        discharge = df[df["Step_Index"] == 7]

        for cycle, group in discharge.groupby("Cycle_Index"):

            capacity = (
                group["Discharge_Capacity(Ah)"].max()
                - group["Discharge_Capacity(Ah)"].min()
            )

            records.append({
                "Cell": cell,
                "File": file.name,
                "Cycle": int(cycle),
                "Start": group["Date_Time"].min(),
                "End": group["Date_Time"].max(),
                "Discharge_Capacity_Ah": capacity,
            })

    summary = pd.DataFrame(records)

    summary = summary.sort_values(
        ["Start", "File", "Cycle"]
    ).reset_index(drop=True)

    # Preserve every extracted cycle in the raw summary.
    summary.to_csv(settings["raw_output"], index=False)

    excluded_records = []

    for _, row in summary.iterrows():
        key = (row["File"], int(row["Cycle"]))

        if key in EXCLUSIONS[cell]:
            excluded_records.append({
                "Cell": cell,
                "File": row["File"],
                "Cycle": int(row["Cycle"]),
                "Start": row["Start"],
                "End": row["End"],
                "Discharge_Capacity_Ah":
                    row["Discharge_Capacity_Ah"],
                "Reason": EXCLUSIONS[cell][key],
            })

    

    # Exclude documented partial cycles and duplicate files.
    excluded_keys = {
        key for key in EXCLUSIONS[cell]
        if key[1] is not None
    }

    duplicate_files = {
        filename
        for filename, cycle in EXCLUSIONS[cell]
        if cycle is None
    }

    clean = summary[
        ~summary.apply(
            lambda row: (
                (row["File"], int(row["Cycle"])) in excluded_keys
                or row["File"] in duplicate_files
            ),
            axis=1
        )
    ].copy()

    clean = clean.sort_values(
        ["Start", "File", "Cycle"]
    ).reset_index(drop=True)

    clean.to_csv(settings["clean_output"], index=False)

    all_exclusions.extend(excluded_records)

    duplicate_exclusions = [
        {
            "Cell": cell,
            "File": filename,
            "Cycle": None,
            "Start": None,
            "End": None,
            "Discharge_Capacity_Ah": None,
            "Reason": reason,
        }
        for (filename, cycle), reason in EXCLUSIONS[cell].items()
        if cycle is None
    ]

    all_exclusions.extend(duplicate_exclusions)

    print(f"Excel files: {len(list(folder.glob('*.xlsx')))}")
    print(f"Raw cycles: {len(summary)}")
    print(f"Clean cycles: {len(clean)}")
    print(f"Partial cycles excluded: {len(excluded_records)}")
    print(f"Duplicate files excluded: {len(duplicate_files)}")
    print(f"Clean cycle records: {len(clean)}")
    print(f"Raw output: {settings['raw_output']}")
    print(f"Clean output: {settings['clean_output']}")


# Save combined exclusion log.
exclusion_log = pd.DataFrame(all_exclusions)

exclusion_path = BASE / "CS2_37_38_exclusion_log.csv"
exclusion_log.to_csv(exclusion_path, index=False)

print("\n" + "=" * 75)
print("CS2_37 AND CS2_38 CYCLE SUMMARY COMPLETE")
print("=" * 75)
print(f"Exclusion log: {exclusion_path}")
print(exclusion_log.to_string(index=False))
