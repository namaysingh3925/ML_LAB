import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
print("Original shape:", X.shape)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

covariance_matrix = np.cov(X_scaled, rowvar=False)
print("\nCovariance matrix:\n", np.round(covariance_matrix, 3))

eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]
print("\nEigenvalues (descending order):\n", np.round(eigenvalues, 4))
print("\nEigenvectors:\n", np.round(eigenvectors, 4))

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("\nFirst 5 transformed records:\n", np.round(X_pca[:5], 3))
print("\nReduced shape:", X_pca.shape)
print("\nExplained variance:", pca.explained_variance_)
print("\nExplained variance ratio:", pca.explained_variance_ratio_)

cumulative = np.cumsum(pca.explained_variance_ratio_)
print("\nCumulative explained variance:", cumulative)

plt.figure(figsize=(7, 5))
plt.bar(["PC1", "PC2"], pca.explained_variance_ratio_)
plt.xlabel("Principal Components"); plt.ylabel("Explained Variance Ratio")
plt.title("Explained Variance"); plt.tight_layout(); plt.show()

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis", s=50)
plt.xlabel("Principal Component 1"); plt.ylabel("Principal Component 2")
plt.title("PCA Visualization of Iris Dataset")
plt.colorbar(scatter, label="Species"); plt.tight_layout(); plt.show()

loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=["PC1", "PC2"])
print("\nPrincipal component loadings:\n", loadings.round(4))
