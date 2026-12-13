import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

iris = load_iris()
X, y = iris.data, iris.target

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method
wcss = []
k_values = range(1, 11)
for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    wcss.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), wcss, marker="o")
plt.xlabel("Number of Clusters (K)"); plt.ylabel("WCSS")
plt.title("Elbow Method"); plt.xticks(list(k_values))
plt.grid(True); plt.tight_layout(); plt.show()

# K-Means with 3 clusters
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

print("Cluster labels:\n", clusters)
print("\nCluster counts:\n", pd.Series(clusters).value_counts().sort_index())
print("\nWCSS:", kmeans.inertia_)
print("Silhouette Score:", silhouette_score(X_scaled, clusters))
print("\nCluster vs Actual Species:\n",
      pd.crosstab(clusters, y, rownames=["Cluster"], colnames=["Actual Species"]))

# PCA visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="viridis", s=50)
plt.xlabel("Principal Component 1"); plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering Visualization")
plt.tight_layout(); plt.show()
