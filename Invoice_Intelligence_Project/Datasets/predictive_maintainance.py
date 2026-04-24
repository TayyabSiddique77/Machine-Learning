import os
import pandas as pd
import kaggle

# 1. Configuration
dataset_id = "arnabbiswas1/microsoft-azure-predictive-maintenance"
output_folder = "azure_dataset"  # Folder where your data will appear in VS Code

# 2. Authenticate and Download
# The unzip=True flag handles the extraction for you automatically
print("Downloading and extracting dataset...")
kaggle.api.dataset_download_files(dataset_id, path=output_folder, unzip=True)

# 3. List the files to confirm what we have
files = os.listdir(output_folder)
print(f"✅ Successfully downloaded to '{output_folder}'. Files found: {files}")

# 4. Load the files into Pandas DataFrames
# This dataset typically contains 5 main files: 
# telemetry, errors, machines, failures, and maintenance
try:
    telemetry = pd.read_csv(f'{output_folder}/PdM_telemetry.csv')
    errors = pd.read_csv(f'{output_folder}/PdM_errors.csv')
    machines = pd.read_csv(f'{output_folder}/PdM_machines.csv')
    failures = pd.read_csv(f'{output_folder}/PdM_failures.csv')
    maint = pd.read_csv(f'{output_folder}/PdM_maint.csv')
    
    print("\n--- Data Preview (Telemetry) ---")
    print(telemetry.head(10))
    
except FileNotFoundError as e:
    print(f"Error loading files: {e}")