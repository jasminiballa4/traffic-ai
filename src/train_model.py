import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib

# =========================
# 1. Load Dataset Safely
# =========================
file_path = "Data/traffic_data.csv"

if not os.path.exists(file_path):
    print(f"❌ File not found: {file_path}")
    exit()

df = pd.read_csv(file_path)

print("✅ Data loaded successfully!")
print(df.head())

# =========================
# 2. Validate Columns
# =========================
required_columns = ["day", "hour", "vehicles_per_min", "signal_green_time"]

for col in required_columns:
    if col not in df.columns:
        print(f"❌ Missing column: {col}")
        exit()

# =========================
# 3. Handle Missing Values
# =========================
df = df.dropna()

# =========================
# 4. Features & Target
# =========================
X = df[["day", "hour", "vehicles_per_min"]]
y = df["signal_green_time"]

# =========================
# 5. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 6. Train Model
# =========================
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 7. Evaluate Model
# =========================
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)

print(f"📊 Model trained successfully!")
print(f"👉 Mean Absolute Error: {mae:.2f} seconds")

# =========================
# 8. Save Model
# =========================
model_path = "Model/traffic_model.pkl"

# Create folder if not exists
os.makedirs("Model", exist_ok=True)

joblib.dump(model, model_path)

print(f"💾 Model saved at: {model_path}")