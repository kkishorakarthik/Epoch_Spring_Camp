import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

file_path = 'clustering_data.csv' 
df = pd.read_csv(file_path)

df = df.dropna(subset=['StateName', 'Latitude', 'Longitude'])
df['Latitude'] = pd.to_numeric(df['Latitude'], errors='coerce')
df['Longitude'] = pd.to_numeric(df['Longitude'], errors='coerce')
df = df.dropna(subset=['Latitude', 'Longitude'])

home_state = 'KARNATAKA'
state_data = df[df['StateName'] == home_state].reset_index(drop=True)

K = 3
# Removed random_state so it picks different points every time
initial = state_data.sample(n=K)
state_coords = state_data[['Longitude', 'Latitude']].values

centroids = initial[['Longitude', 'Latitude']].values.copy()
state_data['Cluster'] = 0

while True:
    for i in range(len(state_data)):
        dist = [np.linalg.norm(centroids[j] - state_coords[i]) for j in range(K)]
        state_data.loc[i, 'Cluster'] = np.argmin(dist)
        
    old_centroids = centroids.copy()
    
    for k in range(K):
        cluster_data = state_data[state_data['Cluster'] == k]
        if len(cluster_data) > 0:
            centroids[k][0] = cluster_data['Longitude'].mean()
            centroids[k][1] = cluster_data['Latitude'].mean()
        else:
            # DEAD CENTROID FIX: Pick a new random point from the dataset
            new_centroid = state_data.sample(n=1)[['Longitude', 'Latitude']].values[0]
            centroids[k][0] = new_centroid[0]
            centroids[k][1] = new_centroid[1]
            
    if np.allclose(old_centroids, centroids):
        break

plt.figure(figsize=(10, 8))

plt.scatter(state_data['Longitude']/100, state_data['Latitude']/100, c=state_data['Cluster'], 
            cmap='rainbow', vmin=0, vmax=K-1, alpha=0.6, s=15)

plt.title(f'Final K-Means Clusters in {home_state}')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()