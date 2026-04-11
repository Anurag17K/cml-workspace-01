import joblib
import pandas as pd
import numpy as np
import time
import os
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient

# --- AZURE ML CONFIGURATION ---
SUBSCRIPTION_ID = "f825dbd4-1283-4877-a585-07af1ca117bf"
RESOURCE_GROUP = "cml-rg-sweden-01"
WORKSPACE_NAME = "cmlworkspace01"

def run_stress_test(num_rows=10000):
    print(f"🚀 Initializing Cloud-Integrated Throughput Stress Test...\n")
    
    # 1. Sync and Load Models (Mirroring your app.py exactly)
    MODELS = {}
    print("🛰️  Syncing with Azure ML Model Registry...")
    try:
        credential = DefaultAzureCredential()
        ml_client = MLClient(credential, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)
        
        registry_names = ["xgb-power-predictor", "xgb-performance-predictor"]
        os.makedirs("./downloaded_models", exist_ok=True)
        
        for name in registry_names:
            latest = ml_client.models.get(name=name, label="latest")
            print(f"⬇️  Downloading '{name}' (Version {latest.version})...")
            ml_client.models.download(name=name, version=latest.version, download_path="./downloaded_models")
        
        # Load the artifacts using the exact paths from your app.py
        MODELS["xgb-power-predictor"] = joblib.load('./downloaded_models/xgb-power-predictor/xgb_power_green500.pkl')
        MODELS["xgb-performance-predictor"] = joblib.load('./downloaded_models/xgb-performance-predictor/xgb_performance_top500.pkl')
        
        print(f"✅ Successfully loaded {len(MODELS)} cloud models into RAM.\n")
    except Exception as e:
        print(f"❌ Cloud Sync Error: {e}")
        return

    # 2. Generate the Synthetic Data
    print(f"📊 Generating {num_rows:,} synthetic supercomputer profiles...")
    df_batch = pd.DataFrame({
        'total_cores': np.random.randint(50000, 5000000, size=num_rows),
        'rpeak_tflops': np.random.uniform(1000.0, 100000.0, size=num_rows)
    })

    # 3. Test Power Predictor
    print("\n🔥 Bombarding Power Predictor (kW)...")
    start_time_power = time.perf_counter()
    MODELS["xgb-power-predictor"].predict(df_batch)
    end_time_power = time.perf_counter()
    
    power_total_time = end_time_power - start_time_power
    power_throughput = num_rows / power_total_time

    # 4. Test Performance Predictor
    print("🔥 Bombarding Performance Predictor (Rmax)...")
    start_time_rmax = time.perf_counter()
    MODELS["xgb-performance-predictor"].predict(df_batch)
    end_time_rmax = time.perf_counter()

    rmax_total_time = end_time_rmax - start_time_rmax
    rmax_throughput = num_rows / rmax_total_time

    # 5. Display Results
    print("\n" + "=" * 50)
    print("📈 MLOPS THROUGHPUT STRESS TEST RESULTS")
    print("=" * 50)
    print(f"Batch Size: {num_rows:,} simulated machines\n")
    
    print("[ Power Predictor Engine ]")
    print(f"  Total Time:    {power_total_time:.4f} seconds")
    print(f"  Throughput:    {power_throughput:,.0f} predictions / second\n")
    
    print("[ Performance Predictor Engine ]")
    print(f"  Total Time:    {rmax_total_time:.4f} seconds")
    print(f"  Throughput:    {rmax_throughput:,.0f} predictions / second")
    print("=" * 50)

if __name__ == "__main__":
    run_stress_test(10000)