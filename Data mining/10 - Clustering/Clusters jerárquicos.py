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

# Cargar el dataset de cáncer de mama
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# Normalizar los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Calcular la matriz de distancias euclídeas
D = pdist(X_scaled, metric='euclidean')
print("Matriz de distancias (fragmento):")
print(np.round(squareform(D)[:5, :5], 2))  # Mostrar solo una parte para no saturar

# Clustering jerárquico (Ward)
Z = linkage(X_scaled, method='ward')

# Dendrograma
plt.figure(figsize=(12, 6))
dendrogram(Z, no_labels=True, truncate_mode='level', p=5)
plt.title('Dendrograma Ward (Breast Cancer Dataset)')
plt.xlabel('Muestras')
plt.ylabel('Distancia')
plt.grid(True)
plt.show()

# Cortar dendrograma para obtener k clusters
k = 3
clusters_k = fcluster(Z, k, criterion='maxclust')
print(f"\nPertenencia a clusters (k={k}):")
print(pd.Series(clusters_k).value_counts().sort_index())

# Cálculo de centroides
centroids = pd.DataFrame([
    X.loc[clusters_k == i].mean()
    for i in range(1, k + 1)
])
centroids.index.name = 'Cluster'
print("\nCentroides por cluster (k=3):")
print(np.round(centroids, 2))

# Índice de silueta
sil_score = silhouette_score(X_scaled, clusters_k)
print(f"\nÍndice de Silueta: {sil_score:.4f}")

# Índice de Calinski-Harabasz
ch_score = calinski_harabasz_score(X_scaled, clusters_k)
print(f"Índice de Calinski-Harabasz: {ch_score:.2f}")


# Coeficiente de aglomeración (Cophenetic Correlation Coefficient)
coph_corr, coph_dists = cophenet(Z, D)
print(f"Coeficiente de aglomeración (Cophenetic Corr.): {coph_corr:.4f}")



# Índice de Dunn (implementación básica)
def dunn_index(X, labels):
    from scipy.spatial.distance import euclidean
    unique_clusters = np.unique(labels)
    inter_dists = []
    intra_dists = []

    for i in unique_clusters:
        cluster_i = X[labels == i]
        intra_dists.append(np.max(pdist(cluster_i)))

        for j in unique_clusters:
            if i < j:
                cluster_j = X[labels == j]
                dist_ij = np.min([euclidean(x, y) for x in cluster_i for y in cluster_j])
                inter_dists.append(dist_ij)

    return np.min(inter_dists) / np.max(intra_dists)

dunn = dunn_index(X_scaled, clusters_k)
print(f"Índice de Dunn: {dunn:.4f}")





# Reducimos a 2 componentes principales para visualizar
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Convertimos en DataFrame para facilidad de visualización
df_pca = pd.DataFrame(X_pca, columns=['PCA1', 'PCA2'])
df_pca['Cluster'] = clusters_k.astype(str)  # Para que seaborn lo trate como categoría

# Visualización con seaborn
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df_pca, x='PCA1', y='PCA2', hue='Cluster', palette='Set2', s=60)
plt.title('Visualización de Clústeres Jerárquicos en Espacio PCA')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.grid(True)
plt.legend(title='Clúster')
plt.show()