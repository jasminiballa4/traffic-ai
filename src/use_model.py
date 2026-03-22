import joblib
import pandas as pd

# Load model
model = joblib.load("Model/traffic_model.pkl")

# Create input as DataFrame (same format as training)
sample = pd.DataFrame({
    "day": [1],
    "hour": [18],
    "vehicles_per_min": [80]
})

prediction = model.predict(sample)

print(f"🚦 Recommended green signal time: {prediction[0]:.2f} seconds")