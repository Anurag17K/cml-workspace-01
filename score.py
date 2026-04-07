import os
import json
import joblib
import pandas as pd
import logging

def init():
    """
    This runs once when the Azure server starts up. 
    It loads your saved AI model into memory.
    """
    global model
    # AZURE_MODEL_DIR is a special folder Azure creates to hold your uploaded files
    model_path = os.path.join(os.environ["AZURE_MODEL_DIR"], "rf_power_model.pkl")
    model = joblib.load(model_path)
    logging.info("HPC Power Model successfully loaded into Azure memory.")

def run(raw_data):
    """
    This runs every time someone sends an API request to your cloud URL.
    """
    try:
        logging.info("Incoming request received.")
        
        # 1. Parse the incoming JSON data from the web request
        data = json.loads(raw_data)["data"]
        
        # 2. Convert it into a Pandas DataFrame exactly like we did locally
        input_df = pd.DataFrame(data)
        
        # 3. Ask the AI for the power prediction
        predictions = model.predict(input_df)
        
        # 4. Send the result back to the user as JSON
        return json.dumps(predictions.tolist())
    
    except Exception as e:
        error = str(e)
        return json.dumps({"error": error})