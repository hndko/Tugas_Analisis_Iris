import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Resolve paths relative to this file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "Dataset", "iris.csv")
IMG_DIR = os.path.join(BASE_DIR, "Images")
REPORT_DIR = os.path.join(BASE_DIR, "Report")

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# 1) Load local dataset
data = pd.read_csv(DATA_PATH)

# 2) Select numeric features only (unsupervised => do not use 'species' column)
X = data.drop(columns=["species"]).values

# 3) Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4) Elbow Method to pick K
inertia = []
K_list = range(1, 11)
for k in K_list:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

# Plot Elbow
plt.figure()
plt.plot(list(K_list), inertia, marker="o")
plt.xlabel("Jumlah Cluster (k)")
plt.ylabel("Inertia")
plt.title("Metode Elbow - Dataset Iris")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "elbow_method.png"))
plt.close()

# 5) Train final K-Means (k=3)
k_final = 3
kmeans = KMeans(n_clusters=k_final, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# 6) Save clustering scatter using first two scaled features
plt.figure()
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters)
plt.xlabel("Fitur 1 (scaled)")
plt.ylabel("Fitur 2 (scaled)")
plt.title("Hasil Clustering K-Means (k=3)")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "hasil_cluster.png"))
plt.close()

# 7) Compute and save summary
out = data.copy()
out["Cluster"] = clusters
summary = out.groupby("Cluster").agg(
    count=("Cluster", "size"),
    sepal_length_mean=("sepal_length", "mean"),
    sepal_width_mean=("sepal_width", "mean"),
    petal_length_mean=("petal_length", "mean"),
    petal_width_mean=("petal_width", "mean")
).reset_index()

summary_path = os.path.join(REPORT_DIR, "cluster_summary.csv")
summary.to_csv(summary_path, index=False)

# 8) Silhouette Score
sil = silhouette_score(X_scaled, clusters)

# 9) Print basic info to console
print("K-Means clustering done.")
print(f"Chosen k = {k_final}")
print(f"Silhouette Score = {sil:.4f}")
print(f"Elbow plot saved to: {os.path.join(IMG_DIR, 'elbow_method.png')}")
print(f"Cluster plot saved to: {os.path.join(IMG_DIR, 'hasil_cluster.png')}")
print(f"Cluster summary saved to: {summary_path}")
