
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# ============================================================
# INPUT FILES
# ============================================================

MODEL_FILE = ROOT / "outputs/calce/CALCE_model_dataset.csv"

FULL_INITIAL = (
    ROOT / "outputs/calce/full_discharge/"
    "CALCE_full_discharge_SOH_Initial.csv"
)

FULL_RATED = (
    ROOT / "outputs/calce/full_discharge/"
    "CALCE_full_discharge_SOH_Rated.csv"
)

MATRIX_INITIAL = (
    ROOT / "outputs/calce/model_matrices/"
    "CALCE_model_SOH_Initial.csv"
)

MATRIX_RATED = (
    ROOT / "outputs/calce/model_matrices/"
    "CALCE_model_SOH_Rated.csv"
)

FOLD_DIR = ROOT / "outputs/calce/grouped_validation"

OUTPUT_DIR = ROOT / "outputs/calce/final_data_quality_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PARTIAL_CYCLES = {
    ("CS2_35", 104),
    ("CS2_35", 364),
    ("CS2_37", 280),
    ("CS2_38", 278),
}

EXPECTED_TEST_BATTERIES = {
    1: "CS2_35",
    2: "CS2_36",
    3: "CS2_37",
    4: "CS2_38",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    return pd.read_csv(path)


def prepare_keys(df, label):

    required = ["Battery_ID", "Global_Cycle"]

    for col in required:

        if col not in df.columns:
            raise ValueError(
                f"{label} missing column: {col}"
            )

    result = df.copy()

    result["Battery_ID"] = (
        result["Battery_ID"]
        .astype(str)
        .str.strip()
    )

    result["Global_Cycle"] = pd.to_numeric(
        result["Global_Cycle"],
        errors="raise"
    ).astype(int)

    if result.duplicated(
        ["Battery_ID", "Global_Cycle"]
    ).any():

        raise ValueError(
            f"Duplicate battery/cycle records in {label}"
        )

    return result


def key_set(df):

    return set(
        zip(
            df["Battery_ID"],
            df["Global_Cycle"]
        )
    )


# ============================================================
# LOAD DATASETS
# ============================================================

print(
    "\n========== CALCE FINAL MODEL CONSISTENCY AUDIT =========="
)

model = prepare_keys(
    load_csv(MODEL_FILE),
    "Model dataset"
)

full_initial = prepare_keys(
    load_csv(FULL_INITIAL),
    "Full Initial"
)

full_rated = prepare_keys(
    load_csv(FULL_RATED),
    "Full Rated"
)

matrix_initial = prepare_keys(
    load_csv(MATRIX_INITIAL),
    "Matrix Initial"
)

matrix_rated = prepare_keys(
    load_csv(MATRIX_RATED),
    "Matrix Rated"
)

datasets = {
    "Model_Dataset": model,
    "Full_Discharge_Initial": full_initial,
    "Full_Discharge_Rated": full_rated,
    "Matrix_Initial": matrix_initial,
    "Matrix_Rated": matrix_rated,
}


# ============================================================
# RECORD COUNTS
# ============================================================

print("\n========== RECORD COUNTS ==========")

for name, df in datasets.items():

    print(f"{name}: {len(df)}")


model_keys = key_set(model)

expected_partial = PARTIAL_CYCLES

expected_full = model_keys - expected_partial


# ============================================================
# PARTIAL CYCLE CHECK
# ============================================================

print("\n========== PARTIAL CYCLE CHECK ==========")

partial_mask = (
    pd.to_numeric(
        model["Partial_Discharge_Flag"],
        errors="raise"
    ) == 1
)

actual_partial = key_set(
    model.loc[partial_mask]
)

print(
    "Expected partial cycles:",
    len(expected_partial)
)

print(
    "Actual partial cycles:",
    len(actual_partial)
)

print(
    "Partial cycle match:",
    actual_partial == expected_partial
)

if actual_partial != expected_partial:

    raise ValueError(
        "Partial cycle identification mismatch"
    )


# ============================================================
# DATASET CONSISTENCY CHECK
# ============================================================

print("\n========== DATASET CONSISTENCY CHECK ==========")

dataset_results = []

for name, df in datasets.items():

    keys = key_set(df)

    partial_present = keys & expected_partial

    missing_full = expected_full - keys

    unknown = keys - model_keys

    print(f"\n{name}")

    print("Records:", len(df))

    print(
        "Partial cycles present:",
        len(partial_present)
    )

    print(
        "Expected full cycles missing:",
        len(missing_full)
    )

    print(
        "Unknown cycles:",
        len(unknown)
    )

    if unknown:

        raise ValueError(
            f"Unknown cycles found in {name}"
        )

    if name in [
        "Full_Discharge_Initial",
        "Full_Discharge_Rated"
    ]:

        if partial_present or missing_full:

            raise ValueError(
                f"Full-discharge mismatch in {name}"
            )

        if keys != expected_full:

            raise ValueError(
                f"Full-discharge key mismatch in {name}"
            )

    else:

        if keys != model_keys:

            raise ValueError(
                f"Original dataset mismatch in {name}"
            )

    dataset_results.append({
        "Dataset": name,
        "Records": len(df),
        "Unique_Batteries": df["Battery_ID"].nunique(),
        "Duplicate_Keys": 0,
        "Partial_Cycles_Present": len(partial_present),
        "Missing_Expected_Full_Cycles": len(missing_full),
        "Unknown_Cycles": len(unknown),
    })


# ============================================================
# MODEL MATRIX TARGET CHECK
# ============================================================

print("\n========== MODEL MATRIX TARGET CHECK ==========")

for name, df, target in [
    ("Matrix_Initial", matrix_initial, "SOH_Initial"),
    ("Matrix_Rated", matrix_rated, "SOH_Rated"),
]:

    if target not in df.columns:

        raise ValueError(
            f"{name} missing target {target}"
        )

    missing = df[target].isna().sum()

    print(
        f"{name}: target={target}, missing={missing}"
    )

    if missing:

        raise ValueError(
            f"Missing target values in {name}"
        )


# ============================================================
# GROUPED VALIDATION FOLD CHECK
# ============================================================

print("\n========== GROUPED VALIDATION FOLD CHECK ==========")

fold_results = []

for target in ["SOH_Initial", "SOH_Rated"]:

    combined_test_keys = set()

    combined_train_keys = set()

    print(f"\nTARGET: {target}")

    for fold_number, expected_battery in (
        EXPECTED_TEST_BATTERIES.items()
    ):

        train_file = (
            FOLD_DIR
            / f"{target}_fold_{fold_number}_train.csv"
        )

        test_file = (
            FOLD_DIR
            / f"{target}_fold_{fold_number}_test.csv"
        )

        train = prepare_keys(
            load_csv(train_file),
            train_file.name
        )

        test = prepare_keys(
            load_csv(test_file),
            test_file.name
        )

        train_keys = key_set(train)

        test_keys = key_set(test)

        train_batteries = set(
            train["Battery_ID"].unique()
        )

        test_batteries = set(
            test["Battery_ID"].unique()
        )

        overlap = train_keys & test_keys

        partial_train = (
            train_keys & expected_partial
        )

        partial_test = (
            test_keys & expected_partial
        )

        unexpected_train = (
            train_keys - expected_full
        )

        unexpected_test = (
            test_keys - expected_full
        )

        print(
            f"\n{target} - Fold {fold_number}"
        )

        print(
            "Expected test battery:",
            expected_battery
        )

        print(
            "Training records:",
            len(train)
        )

        print(
            "Testing records:",
            len(test)
        )

        print(
            "Training batteries:",
            sorted(train_batteries)
        )

        print(
            "Testing batteries:",
            sorted(test_batteries)
        )

        print(
            "Train/test cycle overlap:",
            len(overlap)
        )

        print(
            "Partial cycles in training:",
            len(partial_train)
        )

        print(
            "Partial cycles in testing:",
            len(partial_test)
        )

        if test_batteries != {expected_battery}:

            raise ValueError(
                f"Incorrect test battery in "
                f"{test_file.name}"
            )

        if expected_battery in train_batteries:

            raise ValueError(
                f"Test battery appears in training: "
                f"{train_file.name}"
            )

        if overlap:

            raise ValueError(
                f"Train/test overlap in fold {fold_number}"
            )

        if partial_train or partial_test:

            raise ValueError(
                f"Partial cycle found in fold {fold_number}"
            )

        if unexpected_train or unexpected_test:

            raise ValueError(
                f"Unexpected cycle found in fold {fold_number}"
            )

        if combined_test_keys & test_keys:

            raise ValueError(
                f"Duplicate test cycles across folds "
                f"for {target}"
            )

        combined_test_keys.update(test_keys)

        combined_train_keys.update(train_keys)

        fold_results.append({
            "Target": target,
            "Fold": fold_number,
            "Test_Battery": expected_battery,
            "Train_Records": len(train),
            "Test_Records": len(test),
            "Train_Batteries": ",".join(
                sorted(train_batteries)
            ),
            "Test_Batteries": ",".join(
                sorted(test_batteries)
            ),
            "Train_Test_Overlap": len(overlap),
            "Partial_Cycles": (
                len(partial_train)
                + len(partial_test)
            ),
        })

    missing_cycles = (
        expected_full - combined_test_keys
    )

    unexpected_cycles = (
        combined_test_keys - expected_full
    )

    print(
        f"\n{target} - Combined test-fold coverage"
    )

    print(
        "Unique test cycles:",
        len(combined_test_keys)
    )

    print(
        "Missing full-discharge cycles:",
        len(missing_cycles)
    )

    print(
        "Unexpected cycles:",
        len(unexpected_cycles)
    )

    if missing_cycles or unexpected_cycles:

        raise ValueError(
            f"Grouped test-fold coverage mismatch "
            f"for {target}"
        )

    if combined_test_keys != expected_full:

        raise ValueError(
            f"Test folds do not cover all full cycles "
            f"for {target}"
        )


# ============================================================
# SAVE AUDIT RESULTS
# ============================================================

print("\n========== SAVE AUDIT RESULTS ==========")

dataset_summary = pd.DataFrame(dataset_results)

fold_summary = pd.DataFrame(fold_results)

dataset_summary.to_csv(
    OUTPUT_DIR
    / "CALCE_final_model_consistency_summary.csv",
    index=False
)

fold_summary.to_csv(
    OUTPUT_DIR
    / "CALCE_final_grouped_fold_consistency.csv",
    index=False
)

print("\nSaved:")

print(
    OUTPUT_DIR
    / "CALCE_final_model_consistency_summary.csv"
)

print(
    OUTPUT_DIR
    / "CALCE_final_grouped_fold_consistency.csv"
)


# ============================================================
# FINAL RESULT
# ============================================================

print("\n========== FINAL RESULT ==========")

print(
    "Original model records:",
    len(model)
)

print(
    "Expected full-discharge cycles:",
    len(expected_full)
)

print(
    "Expected partial cycles:",
    len(expected_partial)
)

print(
    "Original matrices validated separately."
)

print(
    "Full-discharge datasets exclude all four partial cycles."
)

print(
    "All grouped validation test folds passed."
)

print(
    "All test-fold cycles accounted for."
)

print(
    "\nAUDIT COMPLETED SUCCESSFULLY"
)
