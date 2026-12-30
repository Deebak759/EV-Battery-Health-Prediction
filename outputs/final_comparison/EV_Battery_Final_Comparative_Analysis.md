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