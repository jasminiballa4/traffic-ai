import os
import joblib
import pandas as pd

# Get base project directory
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# Correct paths
model_path = os.path.join(BASE_DIR, "model", "traffic_model.pkl")
data_path = os.path.join(BASE_DIR, "data", "traffic_data.xlsx")
output_path = os.path.join(BASE_DIR, "data", "simulation_output.xlsx")

# Load model
model = joblib.load(model_path)


def run_simulation():
    print("Running simulation...")

    # Load data
    data = pd.read_excel(data_path)

    # Example: assume model predicts traffic volume
    predictions = model.predict(data)

    # Add predictions to dataframe
    data["Predicted_Traffic"] = predictions

    # Save output
    data.to_excel(output_path, index=False)

    print("Simulation completed. Output saved.")

    return data.head().to_dict()  # return small sample
