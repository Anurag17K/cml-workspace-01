# submit_rmax_job.py
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient, command, Input
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Environment 

credential = DefaultAzureCredential()
ml_client = MLClient(credential, "f825dbd4-1283-4877-a585-07af1ca117bf", "cml-rg-sweden-01", "cmlworkspace01")

custom_env = Environment(
    image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest",
    conda_file="conda.yml", 
    name="xgboost-sklearn-env"
)

job = command(
    code="./src",  
    command="python train_rmax.py --top500_path ${{inputs.top500}}", 
    inputs={
        "top500": Input(
            type=AssetTypes.URI_FILE, 
            path="azureml://subscriptions/f825dbd4-1283-4877-a585-07af1ca117bf/resourcegroups/cml-rg-sweden-01/workspaces/cmlworkspace01/datastores/hpc_blob_storage/paths/top500_all.csv"
        )
    },
    environment=custom_env, 
    compute="cpu-cluster", 
    display_name="xgb-rmax-predictor-training",
    experiment_name="hpc-performance-prediction"
)

returned_job = ml_client.jobs.create_or_update(job)
print(f"✅ Rmax Job submitted! Track here: \n{returned_job.studio_url}")