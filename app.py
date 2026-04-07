from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
import xgboost as xgb
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient

app = Flask(__name__)

# --- AZURE ML WORKSPACE CONFIGURATION ---
# IMPORTANT: Update these three variables with your actual Azure portal details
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
        # DefaultAzureCredential automatically uses the Web App's System-Assigned Managed Identity
        credential = DefaultAzureCredential()
        ml_client = MLClient(credential, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)
        
        # The exact names you used when registering the models in Azure ML Studio
        model_names = [
            "rf_power_model", 
            "fnn_rmax_tflops", 
            "fnn_power_kw", 
            "xgb_power_model", 
            "xgb_label_encoders"
        ]
        
        # Create a local temporary directory for the downloaded files
        os.makedirs("./downloaded_models", exist_ok=True)

        for name in model_names:
            print(f"Downloading {name} (latest version)...")
            latest_model = ml_client.models.get(name=name, label="latest")
            ml_client.models.download(name=name, version=latest_model.version, download_path="./downloaded_models")
        
        # Load the downloaded files into memory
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

@app.route('/')
def home():
    """Returns a status message to verify the API is online."""
    active = list(MODELS.keys())
    return f"HPC Prediction Suite is Live (MLOps Edition). Active Models: {active}"

@app.route('/predict/<model_id>', methods=['POST'])
def predict(model_id):
    """Handles POST requests and routes data to the requested machine learning model."""
    if model_id not in MODELS:
        return jsonify({"error": f"Model '{model_id}' not found."}), 404

    try:
        # Parse the incoming JSON payload
        json_data = request.json.get('data')
        if not json_data:
            return jsonify({"error": "No input data provided"}), 400
        
        df = pd.DataFrame(json_data)

        # --- FEATURE ROUTING LAYER ---
        if model_id == "rf_power":
            # Random Forest expects exactly 2 features
            features = ['rmax_tflops', 'total_cores']
            input_data = df[features].values
            
        elif "fnn" in model_id:
            # Neural Networks expect exactly 8 features
            # (Using the common HPC dataset order for now)
            features = [
                'total_cores', 'nodes', 'rmax_tflops', 'rpeak_tflops', 
                'memory_tb', 'efficiency', 'cores_per_node', 'clock_speed'
            ]
            input_data = df[features].values
            
        elif model_id == "xgb_power":
            # XGBoost expects exactly 10 features
            features = [
                'rmax_tflops', 'rpeak_tflops', 'total_cores', 'nodes', 
                'efficiency', 'memory_tb', 'architecture', 
                'interconnect_family', 'segment', 'region'
            ]
            df_xgb = df[features].copy()
            
            # Apply categorical encoding for XGBoost
            for col, encoder in ENCODERS.items():
                if col in df_xgb.columns:
                    df_xgb[col] = encoder.transform(df_xgb[col].astype(str))
            
            input_data = df_xgb.values
        
        else:
            # Fallback for generic models
            input_data = df.values

        # --- INFERENCE ---
        prediction = MODELS[model_id].predict(input_data)
        
        # Flatten the numpy array to a standard list for JSON serialization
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