import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("traffic_data.csv")

plt.figure(figsize=(10,5))
plt.scatter(df['vehicles_per_min'], df['signal_green_time'])
plt.xlabel('Vehicles per minute')
plt.ylabel('Green time (seconds)')
plt.title('Traffic Load vs Signal Green Time')
plt.grid(True)
plt.show()
