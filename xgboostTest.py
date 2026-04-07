import joblib

# Load your encoders
encoders = joblib.load('xgb_label_encoders.pkl')

print("--- Valid Strings for your XGBoost Model ---")
for col, enc in encoders.items():
    print(f"Column '{col}': {enc.classes_}")