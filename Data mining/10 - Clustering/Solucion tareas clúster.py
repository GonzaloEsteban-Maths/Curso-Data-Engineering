# -*- coding: utf-8 -*-
"""
TAREA DE CLÚSTERES
"""
# Librerías:
    
from sklearn.neighbors import NearestNeighbors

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



"""
Tarea 1: Análisis de clúster jerárquico con el método de Ward
Objetivo: Construir el dendrograma jerárquico utilizando linkage y dendrogram con method='ward'.
Instrucciones:
    • Usa los datos estandarizados.
    • Reducir el número de variables.
    • Representa el dendrograma.
    • Corta el dendrograma para obtener k=3 clústeres usando fcluster.
¿Qué indica la altura a la que se unen los clústeres en el dendrograma?
"""

# Cargar el dataset de cáncer de mama
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# Normalizar los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Clustering jerárquico (Ward)
Z = linkage(X_scaled, method='')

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


# indicar la altura a la que se unen los clústeres

altura_corte = Z[-2, 2]  
print(altura_corte)



"""
Tarea 2: Comparar diferentes métodos de amalgamamiento
Objetivo: Probar otros métodos jerárquicos como single, complete, average, centroid y
median y visualizar sus dendrogramas.
¿Qué diferencias observas entre los dendrogramas generados por cada método?
"""




# Métodos de amalgamamiento
metodos = ['ward','single', 'complete', 'average', 'centroid', 'median']

# Crear subplots
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

i = 0
for metodo in metodos:
    Z = linkage(X_scaled, method=metodo)
    dendrogram(Z, ax=axes[i], no_labels=True, truncate_mode='level', p=5)
    axes[i].set_title('Dendrograma - Método ' + metodo.capitalize())
    axes[i].set_xlabel('Muestras')
    axes[i].set_ylabel('Distancia')
    axes[i].grid(True)
    i += 1



plt.tight_layout()
plt.show()

"""
Tarea 3: Evaluar el número óptimo de clústeres
Objetivo: Utilizar el índice de silueta (silhouette_score) para evaluar cuántos clústeres son
óptimos.
Instrucciones:
Calcula el índice de silueta para k = 2 a k = 10.
Representa el valor en un gráfico de línea.
¿Qué valor de k maximiza el índice de silueta?
"""
siluetas = []

for K in range(2, 10):
    # Clustering jerárquico (Ward)
    Z = linkage(X_scaled, method='ward')
    k = K
    clusters_k = fcluster(Z, k, criterion='maxclust')

    # Índice de silueta
    sil_score = silhouette_score(X_scaled, clusters_k)
    print(f"\nÍndice de Silueta: {sil_score:.4f}")
    siluetas.append(sil_score)

plt.figure(figsize=(12, 6))
plt.plot(range(2,10),siluetas)
plt.title('Siluetas por número de clusteres')
plt.xlabel('k ')
plt.ylabel('Indice de silueta')
plt.grid(True)
plt.show()


"""
Tarea 4: Calcular el resto de métricas índice CH y coeficiente de aglomeración
Calcula también el tamaño de los clústeres, es decir, el número de filas que se encuentran dentro de este.
¿Puedes interpretar cada uno de los índices?
"""

CH = []
Aglome = []

for K in range(2, 10):
    
    Z = linkage(X_scaled, method='ward')
    k = K
    clusters_k = fcluster(Z, k, criterion='maxclust')
    


    # Índice de Calinski-Harabasz
    ch_score = calinski_harabasz_score(X_scaled, clusters_k)
    CH.append(ch_score)
    
    # Calcular la matriz de distancias euclídeas
    D = pdist(X_scaled, metric='euclidean')
    
    # Coeficiente de aglomeración (Cophenetic Correlation Coefficient)
    coph_corr, coph_dists = cophenet(Z, D)
    Aglome.append(coph_corr)
    
    
    
    
plt.figure(figsize=(12, 6))
plt.plot(range(2,10),CH)
plt.title('CH por número de clusteres')
plt.xlabel('k ')
plt.ylabel('CH')
plt.show()


plt.figure(figsize=(12, 6))
plt.plot(range(2,10),Aglome)
plt.title('Aglomeración por número de clusteres')
plt.xlabel('k ')
plt.ylabel('Aglomeración')
plt.show()



"""
Tarea 5: Realizar un análisis de clústers usando la técnica de k-means y haciendo
feature selection.
Objetivo: Implementar un modelo de aglomeración usando k-means.
Instrucciones:
Normaliza los datos
Feature selection:
from sklearn.feature_selection import VarianceThreshold

sel = VarianceThreshold(threshold=0.1)
X_selected = sel.fit_transform(X_scaled)
Implementa k-means.
Busca el número óptimo de k.
Calcula las métricas adecuadas para el análisis de clústers.
¿Qué ventajas ofrece cada método?
"""
# Cargar el dataset de cáncer de mama
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")


sel = VarianceThreshold(threshold=0.01)
X_selected = sel.fit_transform(X)

# Normalizar los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_selected)


siluetas = []
CH = []

for K in range(2, 10):
    # Clustering jerárquico (Ward)
    kmeans = KMeans(n_clusters=K, random_state=42)
    clusters_kmeans = kmeans.fit_predict(X_scaled)

    # Índice de silueta
    sil_score = silhouette_score(X_scaled, clusters_kmeans)
    siluetas.append(sil_score)
    
    # Índice de Calinski-Harabasz
    ch_score = calinski_harabasz_score(X_scaled, clusters_kmeans)
    CH.append(ch_score)
    



plt.figure(figsize=(12, 6))
plt.plot(range(2,10),siluetas)
plt.title('Siluetas por número de clusteres')
plt.xlabel('k ')
plt.ylabel('Indice de silueta')
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(range(2,10),CH)
plt.title('CH por número de clusteres')
plt.xlabel('k ')
plt.ylabel('CH')
plt.grid(True)
plt.show()



"""
Ahora lo vuelvo a hacer pero eliminando las variables altamente correlacionadas
"""

# Cargar el dataset de cáncer de mama
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# Normalizar los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Calcular la matriz de correlación
corr_matrix = pd.DataFrame(X_scaled, columns=X.columns).corr().abs()

# Seleccionar la mitad superior de la matriz de correlación
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# Encontrar columnas con correlación mayor a un umbral (por ejemplo, 0.9)
to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]

print(f"Variables eliminadas por alta correlación: {to_drop}")

# Eliminar las variables del dataset original
X_filtered = pd.DataFrame(X_scaled, columns=X.columns).drop(columns=to_drop)



siluetas = []
CH = []

for K in range(2, 10):
    # Clustering jerárquico (Ward)
    kmeans = KMeans(n_clusters=K, random_state=42)
    clusters_kmeans = kmeans.fit_predict(X_filtered)

    # Índice de silueta
    sil_score = silhouette_score(X_filtered, clusters_kmeans)
    siluetas.append(sil_score)
    
    # Índice de Calinski-Harabasz
    ch_score = calinski_harabasz_score(X_filtered, clusters_kmeans)
    CH.append(ch_score)
    



plt.figure(figsize=(12, 6))
plt.plot(range(2,10),siluetas)
plt.title('Siluetas por número de clusteres')
plt.xlabel('k ')
plt.ylabel('Indice de silueta')
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(range(2,10),CH)
plt.title('CH por número de clusteres')
plt.xlabel('k ')
plt.ylabel('CH')
plt.grid(True)
plt.show()

"""
Tarea 6: Realizar una reducción de dimensionalidad para la visualización de clúster.
Objetivo: Visualizar los clústeres formados usando técnicas de reducción de la dimensionalidad.
Instrucciones:
    • Normaliza los datos
    • Implementa k-means y un método jerárquico.
    • Realiza un ACP.
    • Haz un scatterplot sobre PC1 y PC2, de ambos métodos de clústerización.
¿Qué tiene más sentido?:
Primero ACP y después clústers
Primero clústers y despues ACP (solo visualización)
"""


# Cargar el dataset de cáncer de mama
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# Normalizar los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Clustering jerárquico (Ward)
kmeans = KMeans(n_clusters=2, random_state=42)
clusters_kmeans = kmeans.fit_predict(X_filtered)

# Índice de silueta
sil_score = silhouette_score(X_filtered, clusters_kmeans)
print(f"\nÍndice de Silueta: {sil_score:.4f}")


# Índice de Calinski-Harabasz
ch_score = calinski_harabasz_score(X_filtered, clusters_kmeans)
print(f"Índice de Calinski-Harabasz: {ch_score:.2f}")
    


Z = linkage(X_scaled, method='ward')
k = K
clusters_k = fcluster(Z, 2, criterion='maxclust')


# Índice de Calinski-Harabasz
ch_score = calinski_harabasz_score(X_scaled, clusters_k)
print(f"Índice de Calinski-Harabasz: {ch_score:.2f}")


# Índice de silueta
sil_score = silhouette_score(X_filtered, clusters_k)
print(f"\nÍndice de Silueta: {sil_score:.4f}")

### ------------------ PCA para Visualización ------------------ ###
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Visualizar clusters K-Means
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters_kmeans, palette='Set2', s=50)
plt.title('K-Means (PCA)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.tight_layout()
plt.show()



# Visualización con seaborn
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters_k, palette='Set1', s=50)
plt.title('Visualización de Clústeres Jerárquicos en Espacio PCA')
plt.xlabel('PCA1')
plt.ylabel('PCA2')
plt.tight_layout()
plt.show()

"""
Tarea 7: Realizar un análisis usando DB-SCAN
Objetivo: Realizar un análsis de clústers basado en la densidad de la muestra.
"""

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# Normalizar los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


neighbors = NearestNeighbors(n_neighbors=2)
neighbors_fit = neighbors.fit(X_scaled)
distances, indices = neighbors_fit.kneighbors(X_scaled)

# Ordenamos las distancias del décimo vecino más cercano
distances = np.sort(distances[:, 1])  # 1 porque empieza en 0
plt.plot(distances)
plt.title('Gráfica de k-distancias para DBSCAN')
plt.ylabel('Distancia al 10º vecino más cercano')
plt.xlabel('Puntos ordenados')
plt.grid(True)
plt.show()

# DBSCAN
dbscan_model = DBSCAN(eps=4, min_samples=2)
dbscan_model.fit(X_scaled)
print("Etiquetas DBSCAN:")
print(dbscan_model.labels_)

# Visualización con seaborn
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=dbscan_model.labels_, palette='Set1', s=50)
plt.title('Visualización de Clústeres Jerárquicos en Espacio PCA')
plt.xlabel('PCA1')
plt.ylabel('PCA2')
plt.tight_layout()
plt.show()

"""
Tarea 8: REaliza un análisis de robustez del modelo, utilizando el enfoque de 
"""
