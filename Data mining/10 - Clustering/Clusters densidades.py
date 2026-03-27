from sklearn.datasets import load_breast_cancer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.cluster.hierarchy import cophenet
from sklearn.decomposition import PCA
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_selection import VarianceThreshold
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.neighbors import NearestNeighbors


# generar los datos
X, y = make_moons(n_samples=500, noise=0.1, random_state=42)
X = pd.DataFrame(X, columns=["x1", "x2"])

# Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Gráfica de k-distancias para estimar eps
neighbors = NearestNeighbors(n_neighbors=5)
neighbors_fit = neighbors.fit(X_scaled)
distances, indices = neighbors_fit.kneighbors(X_scaled)
distances = np.sort(distances[:, 4])  # índice 4 por el 5º vecino
plt.plot(distances)
plt.title('Gráfica de k-distancias para DBSCAN')
plt.ylabel('Distancia al 5º vecino más cercano')
plt.xlabel('Puntos ordenados')
plt.grid(True)
plt.show()

# DBSCAN
dbscan_model = DBSCAN(eps=0.4, min_samples=5)
dbscan_model.fit(X_scaled)
labels = dbscan_model.labels_

print("Etiquetas DBSCAN:")
print(np.unique(labels, return_counts=True))

# PCA para visualización (aunque solo son 2D, esto es para mostrar coherencia)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Visualización
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette='Set1', s=50)
plt.title('Visualización de Clústeres DBSCAN en Espacio PCA')
plt.xlabel('PCA1')
plt.ylabel('PCA2')
plt.tight_layout()
plt.show()