from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient, command, Input
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Environment # <--- NEW IMPORT

# 1. Authenticate (Keep your existing details here)
SUBSCRIPTION_ID = "f825dbd4-1283-4877-a585-07af1ca117bf"
RESOURCE_GROUP = "cml-rg-sweden-01"
WORKSPACE_NAME = "cmlworkspace01"

print("Authenticating with Azure...")
credential = DefaultAzureCredential()
ml_client = MLClient(credential, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)
print("✅ Connected to Azure ML Workspace.")

# 2. Define the Custom Environment
print("Building custom cloud environment...")
custom_env = Environment(
    image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest", # Base Linux Image
    conda_file="conda.yml", # Point to the file you just created!
    name="xgboost-sklearn-env",
    description="Custom environment containing Pandas, Scikit-Learn, and XGBoost"
)

# 3. Define the Cloud Job
print("Configuring the dual-dataset training job...")
job = command(
    code="./src",  
    command="python train.py --top500_path ${{inputs.top500}} --green500_path ${{inputs.green500}}", 
    inputs={
        "top500": Input(
            type=AssetTypes.URI_FILE, 
            path="azureml://subscriptions/f825dbd4-1283-4877-a585-07af1ca117bf/resourcegroups/cml-rg-sweden-01/workspaces/cmlworkspace01/datastores/hpc_blob_storage/paths/top500_all.csv"
        ),
        "green500": Input(
            type=AssetTypes.URI_FILE, 
            path="azureml://subscriptions/f825dbd4-1283-4877-a585-07af1ca117bf/resourcegroups/cml-rg-sweden-01/workspaces/cmlworkspace01/datastores/hpc_blob_storage/paths/green500_all.csv"
        )
    },
    environment=custom_env, # <--- We replaced the string with your custom_env!
    compute="cpu-cluster", 
    display_name="xgb-dual-dataset-training",
    experiment_name="hpc-power-prediction"
)

# 4. Submit the Job
print("Submitting job to Azure Compute Cluster...")
returned_job = ml_client.jobs.create_or_update(job)
print(f"✅ Job submitted successfully! Track its progress here:")
print(returned_job.studio_url)