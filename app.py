# app.py
from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient

app = Flask(__name__)

# --- AZURE ML CONFIGURATION ---
SUBSCRIPTION_ID = "f825dbd4-1283-4877-a585-07af1ca117bf"
RESOURCE_GROUP = "cml-rg-sweden-01"
WORKSPACE_NAME = "cmlworkspace01"

MODELS = {}

def load_models_from_workspace():
    print("🛰️  Syncing with Azure ML Model Registry...")
    try:
        credential = DefaultAzureCredential()
        ml_client = MLClient(credential, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)
        
        # Pulling ONLY our two new high-integrity models
        registry_names = ["xgb-power-predictor", "xgb-performance-predictor"]
        
        os.makedirs("./downloaded_models", exist_ok=True)
        for name in registry_names:
            latest = ml_client.models.get(name=name, label="latest")
            ml_client.models.download(name=name, version=latest.version, download_path="./downloaded_models")
        
        # Load the artifacts
        MODELS["xgb-power-predictor"] = joblib.load('./downloaded_models/xgb-power-predictor/xgb_power_green500.pkl')
        MODELS["xgb-performance-predictor"] = joblib.load('./downloaded_models/xgb-performance-predictor/xgb_performance_top500.pkl')
        
        print(f"✅ Successfully loaded {len(MODELS)} cloud models.")
    except Exception as e:
        print(f"❌ Cloud Sync Error: {e}")
        print("⚠️ Attempting to load models locally...")
        # Fallback if Azure login times out (make sure the .pkl files are in the same folder as app.py)
        try:
            MODELS["xgb-power-predictor"] = joblib.load('xgb_power_green500.pkl')
            MODELS["xgb-performance-predictor"] = joblib.load('xgb_performance_top500.pkl')
            print("✅ Successfully loaded local models.")
        except Exception as local_e:
            print(f"❌ Local Load Error: {local_e}")

load_models_from_workspace()

@app.route('/', methods=['GET', 'POST'])
def dashboard():
    context = {
        'active_models': [
            {"id": "xgb-power-predictor", "name": "Power Predictor (kW) - Green500"},
            {"id": "xgb-performance-predictor", "name": "Performance Predictor (Rmax) - Top500"}
        ]
    }
    
    if request.method == 'POST':
        model_id = request.form.get('model_type')
        context['selected_model'] = model_id 
        
        try:
            # The pure mathematical approach: ONLY 2 features needed!
            total_cores = float(request.form.get('total_cores', 0))
            rpeak_tflops = float(request.form.get('rpeak_tflops', 0))

            # Create the DataFrame exactly as the model expects
            df_input = pd.DataFrame({
                'total_cores': [total_cores],
                'rpeak_tflops': [rpeak_tflops]
            })

            if model_id not in MODELS:
                raise ValueError("Model failed to load during startup.")

            # Run Inference
            prediction = MODELS[model_id].predict(df_input)
            context['prediction'] = round(float(prediction[0]), 2)
            
        except Exception as e:
            context['error'] = f"Inference Error: {str(e)}"

    return render_template('index.html', **context)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)