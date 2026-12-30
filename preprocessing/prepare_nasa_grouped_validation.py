
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "outputs" / "nasa" / "model_dataset"

OUTPUT_DIR = (
    ROOT / "outputs" / "nasa" / "grouped_validation"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "SOH_Initial",
    "SOH_Nominal"
]

print("=" * 75)
print("NASA LEAVE-ONE-BATTERY-OUT VALIDATION SPLIT PREPARATION")
print("=" * 75)

summary_rows = []

for target in TARGETS:

    print("\n" + "=" * 75)
    print("TARGET:", target)
    print("=" * 75)

    input_file = (
        INPUT_DIR / f"NASA_model_{target}.csv"
    )

    df = pd.read_csv(input_file)

    if df.duplicated(["Battery_ID", "Cycle_Number"]).any():
        raise ValueError("Duplicate battery-cycle records detected.")

    batteries = sorted(df["Battery_ID"].unique())

    if len(batteries) != 4:
        raise ValueError("Expected exactly four batteries.")

    all_test_records = []

    for fold, held_out in enumerate(batteries, start=1):

        train = df[
            df["Battery_ID"] != held_out
        ].copy()

        test = df[
            df["Battery_ID"] == held_out
        ].copy()

        train = train.sort_values(
            ["Battery_ID", "Cycle_Number"]
        )

        test = test.sort_values("Cycle_Number")

        train_batteries = sorted(
            train["Battery_ID"].unique()
        )

        if held_out in train_batteries:
            raise ValueError("Battery leakage detected.")

        if len(train_batteries) != 3:
            raise ValueError("Expected three training batteries.")

        train_file = (
            OUTPUT_DIR
            / f"{target}_fold_{fold}_train.csv"
        )

        test_file = (
            OUTPUT_DIR
            / f"{target}_fold_{fold}_test.csv"
        )

        train.to_csv(train_file, index=False)
        test.to_csv(test_file, index=False)

        all_test_records.extend(
            test[["Battery_ID", "Cycle_Number"]].to_dict("records")
        )

        summary_rows.append({
            "Target": target,
            "Fold": fold,
            "Held_Out_Battery": held_out,
            "Training_Records": len(train),
            "Testing_Records": len(test),
            "Training_Batteries": ",".join(train_batteries),
            "Test_Batteries": held_out
        })

        print(f"\nFold {fold}: Test battery = {held_out}")
        print("Training batteries:", train_batteries)
        print("Training records:", len(train))
        print("Testing records:", len(test))

    # Validate complete test coverage.
    test_df = pd.DataFrame(all_test_records)

    if len(test_df) != len(df):
        raise ValueError("Incomplete test coverage.")

    if test_df.duplicated(
        ["Battery_ID", "Cycle_Number"]
    ).any():
        raise ValueError("Duplicate test records across folds.")

    if len(test_df) != df[
        ["Battery_ID", "Cycle_Number"]
    ].drop_duplicates().shape[0]:
        raise ValueError("Test coverage does not match source dataset.")

    print("\nComplete test coverage verified:", len(test_df))

summary = pd.DataFrame(summary_rows)

summary_file = (
    OUTPUT_DIR / "NASA_grouped_validation_summary.csv"
)

summary.to_csv(summary_file, index=False)

print("\n" + "=" * 75)
print("GROUPED VALIDATION SUMMARY")
print("=" * 75)

print(summary.to_string(index=False))

print("\nSummary saved:", summary_file)

print("\n" + "=" * 75)
print("NASA GROUPED VALIDATION SPLITS COMPLETED")
print("=" * 75)
