import pandas as pd
import numpy as np

np.random.seed(42)

hours = np.arange(0, 24)
days = np.arange(0, 7)

data = []

for day in days:
    for hour in hours:
        vehicles = np.random.randint(5, 120)

        if vehicles < 30:
            green = np.random.randint(10, 20)
        elif vehicles < 70:
            green = np.random.randint(20, 40)
        else:
            green = np.random.randint(40, 70)

        data.append([day, hour, vehicles, green])

df = pd.DataFrame(data, columns=["day", "hour", "vehicles_per_min", "signal_green_time"])

df.to_csv("traffic_data.csv", index=False)

print("traffic_data.csv generated!")
