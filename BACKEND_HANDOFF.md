\# EV Battery Health Prediction – Backend Handoff



\## 1. Project Overview



This project predicts Electric Vehicle battery State of Health (SOH) using discharge-cycle measurements.



Two datasets are supported:



\- NASA Battery Dataset

\- CALCE Battery Dataset



The backend contains preprocessing pipelines, engineered datasets, trained machine-learning models, model evaluation results, and validation outputs.



The frontend is being developed separately.



\## 2. Project Structure



```text

EV\_Battery\_project/

|

|-- analysis/

|-- dashboard/                 # Frontend development workspace

|-- datasets/

|   |-- CALCE/

|   |-- NASA/                  # Raw NASA data excluded from Git

|-- models/

|-- outputs/

|   |-- calce/

|   |   |-- final\_model/

|   |   |-- full\_discharge/

|   |-- nasa/

|   |   |-- final\_model/

|   |   |-- model\_dataset/

|   |-- final\_comparison/

|-- preprocessing/

|   |-- nasa/

|   |-- CALCE preprocessing scripts

|

|-- BACKEND\_HANDOFF.md

|-- requirements.txt

|-- .gitignore

|-- .gitattributes

```



\## 3. Technologies



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Joblib

\- OpenPyXL



Install dependencies:



```bash

pip install -r requirements.txt

```



\## 4. CALCE Dataset and Model



\### Dataset coverage



Four CALCE battery cells are included:



\- CS2\_35

\- CS2\_36

\- CS2\_37

\- CS2\_38



The combined discharge-feature dataset contains 3,915 records.



Four partial discharge cycles are excluded from the primary full-discharge model dataset, leaving 3,911 records.



\### Feature engineering



The CALCE feature dataset contains:



\- Voltage statistics

\- Current statistics

\- Discharge duration

\- Sample count

\- Discharge energy

\- Discharge capacity

\- SOH targets



\### Final model



Model: Extra Trees Regressor



Model file:



```text

outputs/calce/final\_model/CALCE\_final\_extra\_trees\_model.joblib

```



Configuration:



```text

outputs/calce/final\_model/CALCE\_final\_model\_configuration.json

```



Cross-validation results:



```text

outputs/calce/final\_model/CALCE\_final\_model\_cv\_results.csv

```



The model uses 12 input features:



```python

\[

&#x20;   "Voltage\_Mean",

&#x20;   "Voltage\_Min",

&#x20;   "Voltage\_Max",

&#x20;   "Voltage\_Std",

&#x20;   "Voltage\_Start",

&#x20;   "Voltage\_End",

&#x20;   "Voltage\_Drop",

&#x20;   "Current\_Mean",

&#x20;   "Current\_Abs\_Mean",

&#x20;   "Current\_Min",

&#x20;   "Current\_Max",

&#x20;   "Current\_Std"

]

```



Target:



```text

SOH\_Initial

```



\### CALCE validation results



Four-fold leave-one-battery-out validation:



| Target | MAE | RMSE | R² |

|---|---:|---:|---:|

| SOH\_Initial | 2.6904 | 3.6298 | 0.9532 |

| SOH\_Rated | 2.7704 | 3.7590 | 0.9528 |



The final model was trained on all 3,911 full-discharge records after model selection.



\## 5. NASA Dataset and Model



\### Dataset coverage



The current NASA pipeline covers four batteries:



\- B0005

\- B0006

\- B0007

\- B0018



The combined feature dataset contains 636 discharge records.



This is a selected subset of the NASA dataset, not the entire NASA collection.



\### Feature engineering



The NASA model uses 17 input features:



```python

\[

&#x20;   "Ambient\_Temperature\_C",

&#x20;   "Voltage\_Mean",

&#x20;   "Voltage\_Min",

&#x20;   "Voltage\_Max",

&#x20;   "Voltage\_Std",

&#x20;   "Voltage\_Start",

&#x20;   "Voltage\_End",

&#x20;   "Voltage\_Drop",

&#x20;   "Current\_Mean",

&#x20;   "Current\_Abs\_Mean",

&#x20;   "Current\_Min",

&#x20;   "Current\_Max",

&#x20;   "Current\_Std",

&#x20;   "Temperature\_Mean",

&#x20;   "Temperature\_Min",

&#x20;   "Temperature\_Max",

&#x20;   "Temperature\_Std"

]

```



Targets:



\- SOH\_Initial

\- SOH\_Nominal



\### Final NASA models



SOH\_Initial:



```text

Linear Regression

outputs/nasa/final\_model/NASA\_SOH\_Initial\_model.joblib

```



SOH\_Nominal:



```text

Gradient Boosting Regressor

outputs/nasa/final\_model/NASA\_SOH\_Nominal\_model.joblib

```



Additional files:



```text

outputs/nasa/final\_model/NASA\_final\_model\_configuration.json

outputs/nasa/final\_model/NASA\_model\_verification.csv

```



\### NASA grouped validation results



Four-fold leave-one-battery-out validation:



| Target | Best Model | MAE | RMSE | R² |

|---|---|---:|---:|---:|

| SOH\_Initial | Linear Regression | 2.5305 | 2.9028 | 0.9294 |

| SOH\_Nominal | Gradient Boosting | 3.8236 | 4.3961 | 0.8040 |



The final models were fitted on all 636 records after model selection.



\## 6. Important Model Limitations



These models use features extracted from complete discharge cycles.



They are not currently designed for:



\- Real-time battery monitoring

\- Early-cycle SOH prediction

\- Prediction using only a few manual voltage readings

\- Arbitrary CSV or Excel files without feature compatibility checks



The CALCE and NASA models require different feature sets.



The frontend must validate uploaded datasets before prediction.



Full-discharge duration, sample count, and energy can act as capacity proxies. Therefore, high prediction accuracy must not be interpreted as proof of early or pre-discharge prediction capability.



The validation datasets cover only four batteries per dataset. Generalization to other battery types and operating conditions requires further testing.



\## 7. Frontend Integration Requirements



The frontend should provide the following sections:



1\. Dashboard

2\. SOH Prediction

3\. Dataset Explorer

4\. Battery Analytics

5\. Model Comparison

6\. Reports



\### Dataset Explorer



Users should be able to explore:



\- NASA discharge records

\- CALCE discharge records

\- Battery-wise capacity degradation

\- SOH trends

\- Voltage and current characteristics



Useful processed files:



```text

outputs/nasa/NASA\_master\_discharge\_features.csv



outputs/nasa/model\_dataset/NASA\_model\_dataset.csv



outputs/calce/CALCE\_master\_discharge\_features.csv



outputs/calce/CALCE\_model\_dataset.csv



outputs/calce/full\_discharge/CALCE\_full\_discharge\_SOH\_Initial.csv



outputs/calce/full\_discharge/CALCE\_full\_discharge\_SOH\_Rated.csv

```



\### Custom Dataset Upload



Support CSV and Excel uploads.



Before prediction:



1\. Read the uploaded file.

2\. Check required columns.

3\. Validate numeric values.

4\. Check missing values and invalid records.

5\. Identify whether the dataset is compatible with NASA or CALCE.

6\. Extract the required complete-discharge features.

7\. Display validation results.

8\. Allow prediction only when compatibility checks pass.



Do not directly pass arbitrary uploaded columns into a trained model.



\### Model Loading



Example:



```python

import joblib



calce\_model = joblib.load(

&#x20;   "outputs/calce/final\_model/CALCE\_final\_extra\_trees\_model.joblib"

)



nasa\_initial\_model = joblib.load(

&#x20;   "outputs/nasa/final\_model/NASA\_SOH\_Initial\_model.joblib"

)



nasa\_nominal\_model = joblib.load(

&#x20;   "outputs/nasa/final\_model/NASA\_SOH\_Nominal\_model.joblib"

)

```



The frontend must pass features in the exact order and format expected by each model.



\## 8. Final Model Comparison



Reference file:



```text

outputs/final\_comparison/EV\_Battery\_Final\_Model\_Comparison.csv

```



Comparative analysis:



```text

outputs/final\_comparison/EV\_Battery\_Final\_Comparative\_Analysis.md

```



These files contain the consolidated comparison of the selected NASA and CALCE models.



\## 9. Git and Model Storage



\- Raw NASA datasets are excluded from Git.

\- Python virtual environments are excluded.

\- Trained `.joblib` models are tracked using Git LFS.

\- Processed datasets and selected model outputs are retained for frontend integration.



Install Git LFS if needed:



```bash

git lfs install

```



\## 10. Development Responsibilities



\### Backend



\- Dataset preprocessing

\- Feature engineering

\- Model training

\- Model validation

\- Model storage

\- Prediction interface preparation



\### Frontend



\- User interface

\- Dataset exploration

\- File upload

\- Compatibility validation

\- Model selection

\- Prediction display

\- Visualizations and reports



\## 11. Important Notes



\- NASA and CALCE use separate models and feature sets.

\- SOH\_Initial and SOH\_Nominal are different target definitions.

\- Validation metrics must be reported separately for each dataset and target.

\- Training-fit metrics must not be confused with independent validation results.

\- Uploaded datasets must pass compatibility checks before model prediction.



\*\*Project status:\*\* Backend preprocessing, model training, grouped validation, final model saving, and model verification have been completed for the documented NASA and CALCE subsets.



Frontend development is the next stage.