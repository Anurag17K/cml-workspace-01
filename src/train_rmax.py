# src/train_rmax.py
import argparse
import pandas as pd
import joblib
import os
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top500_path", type=str, help="Path to TOP500 dataset")
    args = parser.parse_args()

    print("Loading TOP500 dataset...")
    df = pd.read_csv(args.top500_path, low_memory=False)
    
    # Target: Actual Performance
    df = df.dropna(subset=['rmax_tflops'])
    print(f"Dataset shape for Rmax Prediction: {df.shape}")

    # Features: What determines performance?
    features = ['rpeak_tflops', 'total_cores', 'architecture', 'interconnect_family', 'region', 'segment']
    
    available_features = [f for f in features if f in df.columns]
    X = df[available_features].copy()
    y = df['rmax_tflops']

    # Encode Categorical Variables
    encoders = {}
    for col in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Rmax Performance Predictor...")
    model = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    
    print(f"✅ Rmax Model R^2 Score: {model.score(X_test, y_test):.4f}")

    os.makedirs('./outputs', exist_ok=True)
    joblib.dump(model, './outputs/xgb_rmax_model.pkl')
    joblib.dump(encoders, './outputs/xgb_rmax_encoders.pkl')
    print("Rmax Models saved successfully.")

if __name__ == "__main__":
    main()