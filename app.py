from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os
import xgboost as xgb
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient

app = Flask(__name__)

# --- AZURE ML WORKSPACE CONFIGURATION ---
SUBSCRIPTION_ID = "f825dbd4-1283-4877-a585-07af1ca117bf"
RESOURCE_GROUP = "cml-rg-sweden-01"
WORKSPACE_NAME = "cmlworkspace01"

# Global dictionaries to hold the models and encoders in memory
MODELS = {}
ENCODERS = {}

def load_models_from_workspace():
    """Authenticates via Managed Identity and downloads models dynamically from Azure ML"""
    print("Initiating MLOps Model Retrieval...")
    global ENCODERS
    
    try:
        credential = DefaultAzureCredential()
        ml_client = MLClient(credential, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)
        
        model_names = [
            "rf_power_model", 
            "fnn_rmax_tflops", 
            "fnn_power_kw", 
            "xgb_power_model", 
            "xgb_label_encoders"
        ]
        
        os.makedirs("./downloaded_models", exist_ok=True)

        for name in model_names:
            print(f"Downloading {name} (latest version)...")
            latest_model = ml_client.models.get(name=name, label="latest")
            ml_client.models.download(name=name, version=latest_model.version, download_path="./downloaded_models")
        
        MODELS["rf_power"] = joblib.load('./downloaded_models/rf_power_model/rf_power_model.pkl')
        MODELS["fnn_tflops"] = joblib.load('./downloaded_models/fnn_rmax_tflops/fnn_rmax_tflops.pkl')
        MODELS["fnn_power"] = joblib.load('./downloaded_models/fnn_power_kw/fnn_power_kw.pkl')
        MODELS["xgb_power"] = joblib.load('./downloaded_models/xgb_power_model/xgb_power_model.pkl')
        
        ENCODERS = joblib.load('./downloaded_models/xgb_label_encoders/xgb_label_encoders.pkl')
        
        print("✅ All models successfully loaded from Azure ML Workspace!")

    except Exception as e:
        print(f"❌ Failed to load models from Workspace: {e}")

# Trigger the download immediately when the server/container starts
load_models_from_workspace()

# ==========================================
# FRONTEND UI ROUTE (DASHBOARD)
# ==========================================
@app.route('/', methods=['GET', 'POST'])
def dashboard():
    """Renders the UI and processes form submissions internally."""
    context = {'active_models': list(MODELS.keys())}
    
    if request.method == 'POST':
        # 1. Get the chosen model from the dropdown
        model_id = request.form.get('model_type')
        
        try:
            # 2. Build the DataFrame exactly like the API does, but from form inputs
            input_dict = {
                "rmax_tflops": [float(request.form.get('rmax_tflops', 1250.5))],
                "rpeak_tflops": [float(request.form.get('rpeak_tflops', 1800.0))],
                "total_cores": [int(request.form.get('total_cores', 450000))],
                "nodes": [int(request.form.get('nodes', 850))],
                "efficiency": [float(request.form.get('efficiency', 68.4))],
                "memory_tb": [float(request.form.get('memory_tb', 128.0))],
                "cores_per_node": [int(request.form.get('cores_per_node', 64))],
                "clock_speed": [float(request.form.get('clock_speed', 2.5))],
                "architecture": [request.form.get('architecture', 'Cluster')],
                "interconnect_family": [request.form.get('interconnect_family', 'Ethernet')],
                "segment": [request.form.get('segment', 'Research')],
                "region": [request.form.get('region', 'Western Europe')]
            }
            
            df = pd.DataFrame(input_dict)
            
            # 3. Internal Feature Routing Layer
            if model_id == "rf_power":
                features = ['rmax_tflops', 'total_cores']
                input_data = df[features].values
            elif "fnn" in model_id:
                features = [
                    'total_cores', 'nodes', 'rmax_tflops', 'rpeak_tflops', 
                    'memory_tb', 'efficiency', 'cores_per_node', 'clock_speed'
                ]
                input_data = df[features].values
            elif model_id == "xgb_power":
                features = [
                    'rmax_tflops', 'rpeak_tflops', 'total_cores', 'nodes', 
                    'efficiency', 'memory_tb', 'architecture', 
                    'interconnect_family', 'segment', 'region'
                ]
                df_xgb = df[features].copy()
                for col, encoder in ENCODERS.items():
                    if col in df_xgb.columns:
                        df_xgb[col] = encoder.transform(df_xgb[col].astype(str))
                input_data = df_xgb.values
            else:
                input_data = df.values

            # 4. Execute Internal Inference
            prediction = MODELS[model_id].predict(input_data)
            
            # 5. Pass the result back to the HTML template
            context['prediction'] = round(float(prediction[0]), 2)
            context['selected_model'] = model_id
            
        except Exception as e:
            context['error'] = f"Prediction Error: {str(e)}"

    # Render the HTML file
    return render_template('index.html', **context)

# ==========================================
# BACKEND API ROUTE (HEADLESS)
# ==========================================
@app.route('/predict/<model_id>', methods=['POST'])
def predict(model_id):
    """Handles POST requests and routes data to the requested machine learning model."""
    if model_id not in MODELS:
        return jsonify({"error": f"Model '{model_id}' not found."}), 404

    try:
        json_data = request.json.get('data')
        if not json_data:
            return jsonify({"error": "No input data provided"}), 400
        
        df = pd.DataFrame(json_data)

        # --- FEATURE ROUTING LAYER ---
        if model_id == "rf_power":
            features = ['rmax_tflops', 'total_cores']
            input_data = df[features].values
            
        elif "fnn" in model_id:
            features = [
                'total_cores', 'nodes', 'rmax_tflops', 'rpeak_tflops', 
                'memory_tb', 'efficiency', 'cores_per_node', 'clock_speed'
            ]
            input_data = df[features].values
            
        elif model_id == "xgb_power":
            features = [
                'rmax_tflops', 'rpeak_tflops', 'total_cores', 'nodes', 
                'efficiency', 'memory_tb', 'architecture', 
                'interconnect_family', 'segment', 'region'
            ]
            df_xgb = df[features].copy()
            for col, encoder in ENCODERS.items():
                if col in df_xgb.columns:
                    df_xgb[col] = encoder.transform(df_xgb[col].astype(str))
            input_data = df_xgb.values
        else:
            input_data = df.values

        # --- INFERENCE ---
        prediction = MODELS[model_id].predict(input_data)
        
        if isinstance(prediction, np.ndarray):
            result = prediction.tolist()
        else:
            result = [prediction]

        return jsonify({
            "model_id": model_id,
            "prediction": result,
            "status": "success"
        })

    except Exception as e:
        return jsonify({"error": f"Inference failed: {str(e)}"}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)