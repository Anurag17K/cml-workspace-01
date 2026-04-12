import argparse
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import mlflow
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, help="Path to raw TOP500 CSV")
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--max_depth", type=int, default=6)
    args = parser.parse_args()

    mlflow.autolog()

    print(f"Loading TOP500 data from: {args.data}")
    df = pd.read_csv(args.data, low_memory=False)
    
    # Standardize column names
    df.columns = df.columns.str.lower().str.replace(' ', '_').str.strip()
    
    # Safely find the Rmax (Actual Performance) and Rpeak (Theoretical Performance) columns
    target = 'rmax_tflops' if 'rmax_tflops' in df.columns else 'rmax'
    rpeak_col = 'rpeak_tflops' if 'rpeak_tflops' in df.columns else 'rpeak'
    cores_col = 'total_cores' if 'total_cores' in df.columns else 'cores'

    features = [cores_col, rpeak_col]
    
    # Clean and enforce numeric types
    df_clean = df[features + [target]].copy()
    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
    # We have over 33,000 rows, so dropping NaNs leaves us with a massive dataset
    df_clean = df_clean.dropna()

    X = df_clean[features]
    y = df_clean[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = XGBRegressor(
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        n_estimators=300, 
        tree_method="hist"
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"✅ Final TOP500 R2: {r2}")
    print(f"✅ Final TOP500 RMSE: {rmse} TFlops")
    
    # Save Model
    os.makedirs('outputs', exist_ok=True)
    joblib.dump(model, "outputs/xgb_performance_top500.pkl")

if __name__ == "__main__":
    main()
