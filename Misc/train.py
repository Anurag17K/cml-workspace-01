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
    parser.add_argument("--data", type=str, help="Path to raw GREEN500 CSV")
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--max_depth", type=int, default=6)
    args = parser.parse_args()

    mlflow.autolog()

    print(f"Loading GREEN500 data from: {args.data}")
    df = pd.read_csv(args.data, low_memory=False)
    
    # 1. Standardize column names (lowercase, replace spaces with underscores)
    df.columns = df.columns.str.lower().str.replace(' ', '_').str.strip()
    
    # 2. Find the correct columns dynamically
    target = 'power_kw' if 'power_kw' in df.columns else 'power'
    cores_col = 'total_cores' if 'total_cores' in df.columns else 'cores'
    rpeak_col = 'rpeak_tflops' if 'rpeak_tflops' in df.columns else 'rpeak'
    
    if target not in df.columns or cores_col not in df.columns or rpeak_col not in df.columns:
        print(f"Available columns: {df.columns.tolist()}")
        raise ValueError("CRITICAL: Missing core numerical columns in Green500 data!")

    features = [cores_col, rpeak_col]
    
    # 3. Clean and enforce numeric types
    df_clean = df[features + [target]].copy()
    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
    # Drop rows where power is missing
    df_clean = df_clean.dropna()

    X = df_clean[features]
    y = df_clean[target]

    # 4. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Train XGBoost
    model = XGBRegressor(
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        n_estimators=300, 
        tree_method="hist"
    )
    model.fit(X_train, y_train)

    # 6. Evaluate
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"✅ Final R2: {r2}")
    print(f"✅ Final RMSE: {rmse} kW")
    
    # 7. Save Model
    os.makedirs('outputs', exist_ok=True)
    joblib.dump(model, "outputs/xgb_power_green500.pkl")

if __name__ == "__main__":
    main()
