import requests
import time
import json

# --- CONFIGURATION ---
# Replace with your actual Azure URL
BASE_URL = "https://cml-webapp01-bxe4gxchb9bthphb.germanywestcentral-01.azurewebsites.net/predict"

# This payload contains all 10 features required by the XGBoost model.
# The other models (RF and FNN) will only use the subsets they need.
test_payload = {
    "data": [{
        # Numerical Features (Must include all 8 for FNN)
        "rmax_tflops": 1250.5,
        "rpeak_tflops": 1800.0,
        "total_cores": 450000,
        "nodes": 850,
        "efficiency": 68.4,
        "memory_tb": 128.0,
        "cores_per_node": 64, 
        "clock_speed": 2.5,   
        
        # Categorical Features (Matched to your specific pkl encoders)
        "architecture": "Cluster", 
        "interconnect_family": "Ethernet", 
        "segment": "Research",
        "region": "Western Europe", 
        "system_family": "Cluster"
    }]
}

# The list of model IDs as defined in your Azure app.py dictionary
models_to_test = ['rf_power', 'fnn_power', 'xgb_power', 'fnn_tflops']

def run_comparison():
    print(f"🚀 Starting HPC Prediction Suite Test")
    print(f"Target URL: {BASE_URL}")
    print("-" * 65)
    print(f"{'Model ID':<15} | {'Result':<18} | {'Latency (ms)':<12} | {'Status'}")
    print("-" * 65)

    for model_id in models_to_test:
        url = f"{BASE_URL}/{model_id}"
        
        start_time = time.perf_counter()
        try:
            response = requests.post(url, json=test_payload, timeout=10)
            end_time = time.perf_counter()
            
            latency = (end_time - start_time) * 1000 # Convert to milliseconds
            
            if response.status_code == 200:
                result = response.json()
                prediction = result.get('prediction', [0])[0]
                # Format output: show value if successful
                print(f"{model_id:<15} | {prediction:<18.4f} | {latency:<12.2f} | ✅ OK")
            else:
                # Handle 400/500 errors from the server
                error_msg = response.json().get('error', 'Unknown Error')
                print(f"{model_id:<15} | {'ERROR':<18} | {latency:<12.2f} | ❌ {response.status_code}")
                print(f"   ↳ Server says: {error_msg}")

        except Exception as e:
            print(f"{model_id:<15} | {'CONNECTION FAIL':<18} | {'N/A':<12} | ❌")
            print(f"   ↳ Logic error: {e}")

    print("-" * 65)
    print(f"Tests Complete. Current Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    run_comparison()