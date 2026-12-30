
from pathlib import Path
import json
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "outputs" / "calce" / "final_model"

MODEL_FILE = MODEL_DIR / "CALCE_final_extra_trees_model.joblib"
CONFIG_FILE = MODEL_DIR / "CALCE_final_model_configuration.json"

DATA_FILE = (
    ROOT / "outputs" / "calce" / "full_discharge"
    / "CALCE_full_discharge_SOH_Initial.csv"
)

print("=" * 70)
print("CALCE FINAL MODEL VERIFICATION")
print("=" * 70)

# Check required files.
for file in [MODEL_FILE, CONFIG_FILE, DATA_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"File not found: {file}")

# Load model and configuration.
model = joblib.load(MODEL_FILE)

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

features = config["features"]
target = config["target"]

# Load one actual record.
df = pd.read_csv(DATA_FILE)

sample = df.iloc[[0]]

X_sample = sample[features]

actual_soh = float(sample[target].iloc[0])

# Generate prediction.
predicted_soh = float(model.predict(X_sample)[0])

print("\nMODEL LOADING")
print("Model loaded successfully:", type(model).__name__)

print("\nMODEL CONFIGURATION")
print("Target:", target)
print("Number of features:", len(features))
print("Training records:", config["training_records"])

print("\nTEST PREDICTION")
print("Battery:", sample["Battery_ID"].iloc[0])
print("Global cycle:", sample["Global_Cycle"].iloc[0])
print(f"Actual SOH: {actual_soh:.4f}%")
print(f"Predicted SOH: {predicted_soh:.4f}%")
print(f"Absolute error: {abs(actual_soh - predicted_soh):.4f}")

# Basic validation.
if not 0 <= predicted_soh <= 100:
    raise ValueError("Prediction outside expected SOH range.")

if pd.isna(predicted_soh):
    raise ValueError("Prediction is missing.")

print("\n" + "=" * 70)
print("FINAL MODEL VERIFICATION PASSED")
print("=" * 70)
