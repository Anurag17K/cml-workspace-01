# src/train.py
import argparse
import pandas as pd
import joblib
import os
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler # <--- NEW: StandardScaler

def main():
    # 1. Catch BOTH data paths sent by the Azure Cluster
    parser = argparse.ArgumentParser()
    parser.add_argument("--top500_path", type=str, help="Path to TOP500 dataset")
    parser.add_argument("--green500_path", type=str, help="Path to GREEN500 dataset")
    args = parser.parse_args()

    # 2. Read both files
    print("Loading datasets from Azure Blob Storage...")
    df_top = pd.read_csv(args.top500_path, low_memory=False)
    df_green = pd.read_csv(args.green500_path, low_memory=False)

    # 3. The Cloud Merge
    print("Merging TOP500 and GREEN500 datasets...")
    df_green['top500_rank'] = df_green['top500_rank'].fillna(df_green['rank'])
    
    df_merged = pd.merge(
        df_top, df_green, 
        left_on=['year', 'month', 'rank'], right_on=['year', 'month', 'top500_rank'], 
        how='inner', suffixes=('_top', '_green')
    ) 

    # 4. Target Selection & Cleanup
    target_col = 'total_power' if 'total_power' in df_merged.columns else 'power_kw'
    df_merged = df_merged.dropna(subset=[target_col])

    # 5. Feature Selection
    desired_features = [
        'rmax_tflops', 'rpeak_tflops', 'total_cores_top', 
        'architecture_top', 'interconnect_family_top', 'region_top'
    ]
    
    available_features = [f for f in desired_features if f in df_merged.columns]
    X = df_merged[available_features].copy()
    y = df_merged[target_col] 

    # 6. Encode Categorical Variables
    encoders = {}
    for col in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    # 7. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ==========================================
    # 8. DATA SCALING (The FNN Fix)
    # ==========================================
    print("Scaling features to Mean=0, Variance=1...")
    scaler = StandardScaler()
    
    # We "fit" the scaler ONLY on the training data to prevent data leakage, 
    # then we transform both train and test sets.
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ==========================================
    # 9. TRAIN THE MODELS (Using Scaled Data)
    # ==========================================
    
    print("--- Training Baseline Linear Regression ---")
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    lr_score = lr_model.score(X_test_scaled, y_test)

    print("--- Training Advanced XGBoost Model ---")
    xgb_model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    xgb_model.fit(X_train_scaled, y_train)
    xgb_score = xgb_model.score(X_test_scaled, y_test)
    
    print("--- Training Feed-Forward Neural Network ---")
    # Increased max_iter to give the network more time to find the bottom of the gradient
    fnn_model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    fnn_model.fit(X_train_scaled, y_train)
    fnn_score = fnn_model.score(X_test_scaled, y_test)
    
    print(f"========================================")
    print(f"📉 Baseline Linear Regression R^2: {lr_score:.4f}")
    print(f"🚀 Advanced XGBoost R^2:           {xgb_score:.4f}")
    print(f"🧠 Deep Learning FNN R^2:          {fnn_score:.4f}")
    print(f"========================================")

    # ==========================================
    # 10. SAVE ARTIFACTS
    # ==========================================
    os.makedirs('./outputs', exist_ok=True)
    
    joblib.dump(lr_model, './outputs/lr_power_model.pkl')
    joblib.dump(xgb_model, './outputs/xgb_power_model.pkl')
    joblib.dump(fnn_model, './outputs/fnn_power_kw.pkl') 
    joblib.dump(encoders, './outputs/xgb_label_encoders.pkl')
    joblib.dump(scaler, './outputs/standard_scaler.pkl') # <--- NEW: Save the Scaler!
    
    print("Models and Scaler saved successfully to ./outputs. Training complete.")

if __name__ == "__main__":
    main()