import joblib

model = joblib.load("traffic_model.pkl")

def make_decision(simulation_data):
    day = simulation_data["day"]
    hour = simulation_data["hour"]
    traffic = simulation_data["vehicles_per_min"]

    prediction = model.predict([[day, hour, traffic]])

    return f"Set green signal to {prediction[0]:.2f} seconds"