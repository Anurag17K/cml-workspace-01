import joblib

# Load your local FNN model
model = joblib.load('fnn_power_kw.pkl')

print("--- FNN Model Requirements ---")
# Check if the pipeline has feature names stored
if hasattr(model, 'feature_names_in_'):
    print("Required Feature Order:")
    for i, name in enumerate(model.feature_names_in_):
        print(f"{i+1}. {name}")
else:
    print("Feature names not found. Checking the Scaler...")
    # If it's a standard pipeline, we can check the n_features_in_
    print(f"Number of features expected: {model.named_steps['scaler'].n_features_in_}")