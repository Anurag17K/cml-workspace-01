from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient

app = Flask(__name__)

# --- AZURE ML WORKSPACE CONFIGURATION ---
SUBSCRIPTION_ID = "f825dbd4-1283-4877-a585-07af1ca117bf"
RESOURCE_GROUP = "cml-rg-sweden-01"
WORKSPACE_NAME = "cmlworkspace01"

MODELS = {}
POWER_ENCODERS = {}
RMAX_ENCODERS = {}
SCALER = None

def load_models_from_workspace():
    """Syncs the local dashboard with the latest Azure ML registered models."""
    global SCALER, POWER_ENCODERS, RMAX_ENCODERS
    print("🛰️  Syncing with Azure ML Model Registry...")
    
    try:
        credential = DefaultAzureCredential()
        ml_client = MLClient(credential, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)
        
        # Match these EXACTLY to the names you used when clicking 'Register' in Azure
        registry_names = [
            "xgb_power_model", 
            "xgb_label_encoders",
            "lr_power_model",       
            "xgb_rmax_model",       
            "xgb_rmax_encoders",
            "fnn_power_model",      
            "standard_scaler"       
        ]
        
        os.makedirs("./downloaded_models", exist_ok=True)

        for name in registry_names:
            print(f"Checking for {name}...")
            latest = ml_client.models.get(name=name, label="latest")
            ml_client.models.download(name=name, version=latest.version, download_path="./downloaded_models")
        
        # Load models into memory
        MODELS["xgb_power"] = joblib.load('./downloaded_models/xgb_power_model/xgb_power_model.pkl')
        MODELS["lr_power"] = joblib.load('./downloaded_models/lr_power_model/lr_power_model.pkl')
        MODELS["fnn_power"] = joblib.load('./downloaded_models/fnn_power_model/fnn_power_kw.pkl')
        MODELS["xgb_rmax"] = joblib.load('./downloaded_models/xgb_rmax_model/xgb_rmax_model.pkl')
        
        # Load Preprocessors
        POWER_ENCODERS = joblib.load('./downloaded_models/xgb_label_encoders/xgb_label_encoders.pkl')
        RMAX_ENCODERS = joblib.load('./downloaded_models/xgb_rmax_encoders/xgb_rmax_encoders.pkl')
        SCALER = joblib.load('./downloaded_models/standard_scaler/standard_scaler.pkl')
        
        print("✅ Dashboard is live with the latest Cloud-trained models!")

    except Exception as e:
        print(f"❌ MLOps Sync Failed: {e}")

load_models_from_workspace()

@app.route('/', methods=['GET', 'POST'])
def dashboard():
    context = {'active_models': list(MODELS.keys())}
    
    if request.method == 'POST':
        model_id = request.form.get('model_type')
        try:
            # 1. Capture user inputs from the HTML form
            input_dict = {
                "rmax_tflops": [float(request.form.get('rmax_tflops', 1250.5))],
                "rpeak_tflops": [float(request.form.get('rpeak_tflops', 1800.0))],
                "total_cores": [int(request.form.get('total_cores', 450000))],
                "architecture": [request.form.get('architecture', 'Cluster')],
                "interconnect_family": [request.form.get('interconnect_family', 'Infiniband')],
                "region": [request.form.get('region', 'Western Europe')],
                "segment": [request.form.get('segment', 'Research')]
            }
            
            df = pd.DataFrame(input_dict)

            # 2. Intelligent Routing & Preprocessing Layer
            if "power" in model_id:
                # Power models expect features with '_top' suffixes from our merge
                features = ['rmax_tflops', 'rpeak_tflops', 'total_cores', 'architecture', 'interconnect_family', 'region']
                df_proc = df[features].copy()
                df_proc.columns = ['rmax_tflops', 'rpeak_tflops', 'total_cores_top', 'architecture_top', 'interconnect_family_top', 'region_top']
                
                # Encode strings to numbers
                for col, enc in POWER_ENCODERS.items():
                    df_proc[col] = enc.transform(df_proc[col].astype(str))
                
                # If it's the Neural Network, we MUST apply the scaler
                final_input = SCALER.transform(df_proc.values) if model_id == "fnn_power" else df_proc.values

            elif "rmax" in model_id:
                features = ['rpeak_tflops', 'total_cores', 'architecture', 'interconnect_family', 'region', 'segment']
                df_proc = df[features].copy()
                
                # Use the specific Rmax encoders
                for col, enc in RMAX_ENCODERS.items():
                    df_proc[col] = enc.transform(df_proc[col].astype(str))
                final_input = df_proc.values

            # 3. Inference
            prediction = MODELS[model_id].predict(final_input)
            context['prediction'] = round(float(prediction[0]), 2)
            context['selected_model'] = model_id
            
        except Exception as e:
            context['error'] = f"Inference Error: {str(e)}"

    return render_template('index.html', **context)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)