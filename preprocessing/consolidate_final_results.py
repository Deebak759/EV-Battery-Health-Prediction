
from pathlib import Path
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs" / "final_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FINAL MODEL RESULTS
# ============================================================

results = [
    {
        "Dataset": "NASA",
        "SOH_Target": "SOH_Initial",
        "Best_Model": "Linear Regression",
        "MAE": 2.5305,
        "RMSE": 2.9028,
        "R2": 0.9294,
        "Records": 636
    },
    {
        "Dataset": "NASA",
        "SOH_Target": "SOH_Nominal",
        "Best_Model": "Gradient Boosting",
        "MAE": 3.8236,
        "RMSE": 4.3961,
        "R2": 0.8040,
        "Records": 636
    },
    {
        "Dataset": "CALCE",
        "SOH_Target": "SOH_Initial",
        "Best_Model": "Extra Trees",
        "MAE": 2.6904,
        "RMSE": 3.6298,
        "R2": 0.9532,
        "Records": 3911
    },
    {
        "Dataset": "CALCE",
        "SOH_Target": "SOH_Rated",
        "Best_Model": "Extra Trees",
        "MAE": 2.7704,
        "RMSE": 3.7590,
        "R2": 0.9528,
        "Records": 3911
    }
]


# ============================================================
# CREATE COMPARISON CSV
# ============================================================

df = pd.DataFrame(results)

csv_path = (
    OUTPUT_DIR / "EV_Battery_Final_Model_Comparison.csv"
)

df.to_csv(csv_path, index=False)


# ============================================================
# CREATE FINAL COMPARATIVE ANALYSIS
# ============================================================

report = """
# EV Battery Health Prediction
## Final Comparative Analysis: NASA and CALCE

### 1. Dataset Overview

| Dataset | Batteries | Model Evaluation Records |
|---|---:|---:|
| NASA | 4 | 636 |
| CALCE | 4 | 3911 |

NASA batteries: B0005, B0006, B0007 and B0018.

CALCE batteries: CS2_35, CS2_36, CS2_37 and CS2_38.

The CALCE evaluation uses 3911 full-discharge records.
Four partial discharge records were excluded from primary model evaluation.

### 2. Best Model Performance

| Dataset | SOH Target | Best Model | MAE (%) | RMSE (%) | R2 |
|---|---|---|---:|---:|---:|
| NASA | SOH_Initial | Linear Regression | 2.5305 | 2.9028 | 0.9294 |
| NASA | SOH_Nominal | Gradient Boosting | 3.8236 | 4.3961 | 0.8040 |
| CALCE | SOH_Initial | Extra Trees | 2.6904 | 3.6298 | 0.9532 |
| CALCE | SOH_Rated | Extra Trees | 2.7704 | 3.7590 | 0.9528 |

### 3. Comparative Findings

- Linear Regression performed best for NASA SOH_Initial.
- Gradient Boosting performed best for NASA SOH_Nominal.
- Extra Trees performed best for both CALCE SOH targets.
- Both datasets achieved useful SOH estimation performance.
- Model performance varied across individual batteries.

### 4. Important Methodological Differences

NASA SOH_Nominal uses a nominal capacity of 2 Ah.

CALCE SOH_Rated uses an assumed rated capacity of 1.1 Ah.

NASA modelling uses 17 discharge-derived voltage, current and
temperature features.

The reported CALCE baseline uses voltage and current features.

The validation procedures and feature sets differ. Therefore,
the performance metrics should not be treated as a direct
controlled comparison between datasets.

### 5. Limitations

1. Only four independent batteries were available in each dataset.
2. The models use features derived from complete discharge records.
3. The current experiments demonstrate post-discharge SOH estimation,
   not real-time or early-cycle prediction.
4. Battery-specific prediction errors remain.
5. The CALCE rated-capacity assumption should be documented.

### 6. Conclusion

The project successfully developed and evaluated machine-learning
models for estimating battery State of Health using NASA and CALCE
battery datasets.

Different algorithms performed best for different SOH targets.

The results demonstrate the potential of discharge-based electrical
features for battery health estimation.

Further validation using additional independent batteries and
early-discharge features would be necessary before real-time
deployment.
"""


report_path = (
    OUTPUT_DIR / "EV_Battery_Final_Comparative_Analysis.md"
)

report_path.write_text(report.strip(), encoding="utf-8")


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("=" * 75)
print("EV BATTERY FINAL RESULTS CONSOLIDATION")
print("=" * 75)

print("\nFINAL MODEL COMPARISON")

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 75)
print("CONSOLIDATION COMPLETED")
print("=" * 75)

print(f"\nCSV saved: {csv_path}")
print(f"Analysis saved: {report_path}")
