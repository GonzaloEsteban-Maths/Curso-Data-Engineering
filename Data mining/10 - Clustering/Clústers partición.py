# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 07:20:27 2025

@author: goess
"""

from sklearn.datasets import load_breast_cancer
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.decomposition import PCA
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns




# Cargar el dataset de cáncer de mama
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# Normalizar los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

"""
# Calcular la matriz de correlación
corr_matrix = pd.DataFrame(X_scaled, columns=X.columns).corr().abs()

# Seleccionar la mitad superior de la matriz de correlación
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# Encontrar columnas con correlación mayor a un umbral (por ejemplo, 0.9)
to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]

print(f"Variables eliminadas por alta correlación: {to_drop}")

# Eliminar las variables del dataset original
X_filtered = pd.DataFrame(X_scaled, columns=X.columns).drop(columns=to_drop)
"""

# Eliminar variables con varianza muy baja
"""
from sklearn.feature_selection import VarianceThreshold

sel = VarianceThreshold(threshold=0.01)
X_selected = sel.fit_transform(X_scaled)
"""

# Número de clusters
k = 3



### ------------------ K-MEANS ------------------ ###
kmeans = KMeans(n_clusters=k, random_state=42)
clusters_kmeans = kmeans.fit_predict(X_scaled)

# Centroides
centroids_kmeans = pd.DataFrame(kmeans.cluster_centers_, columns=X.columns)
centroids_kmeans.index.name = 'Cluster'

# Evaluación
sil_kmeans = silhouette_score(X_scaled, clusters_kmeans)
ch_kmeans = calinski_harabasz_score(X_scaled, clusters_kmeans)

print("=== K-MEANS ===")
print(f"Índice de Silueta: {sil_kmeans:.4f}")
print(f"Índice de Calinski-Harabasz: {ch_kmeans:.2f}")
print("\nTamaño de los clusters:")
print(pd.Series(clusters_kmeans).value_counts().sort_index())
print("\nCentroides de K-Means:")
print(np.round(centroids_kmeans, 2))





### ------------------ PCA para Visualización ------------------ ###
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Visualizar clusters K-Means
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters_kmeans, palette='Set2', s=50)
plt.title('K-Means (PCA)')
plt.xlabel('PC1')
plt.ylabel('PC2')



plt.tight_layout()
plt.show()
