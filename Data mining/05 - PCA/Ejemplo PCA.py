# -*- coding: utf-8 -*-
"""
Created on Thu Mar 20 07:18:22 2025

@author: goess
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Cargar los datos
datos = pd.read_csv("https://vincentarelbundock.github.io/Rdatasets/csv/datasets/USArrests.csv", index_col=0)
print(datos.head())

# Nube de puntos
sns.pairplot(datos)
plt.show()

# Boxplot para ver diferencias de escala
plt.figure(figsize=(8, 6))
plt.boxplot(datos.values, labels=datos.columns)
plt.title("Boxplot de las variables")
plt.show()

# Matriz de correlación
R = datos.corr().round(2)
print(R)
print("Determinante de la matriz de correlación:", np.linalg.det(R))

# Aplicar PCA con datos estandarizados
scaler = StandardScaler()
datos_scaled = scaler.fit_transform(datos)

pca = PCA()
pca.fit(datos_scaled)

# Resumen de PCA
print("Varianza explicada por cada componente:")
print(pca.explained_variance_ratio_)
print("Varianza acumulada:")
print(np.cumsum(pca.explained_variance_ratio_))

# Scree plot
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(pca.explained_variance_ratio_)+1), pca.explained_variance_ratio_, marker='o', color='blue')
plt.title("Scree Plot")
plt.xlabel("Número de Componentes")
plt.ylabel("Varianza Explicada")
plt.grid()
plt.show()

# Loadings (Coeficientes de las PCAs)
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
print("Loadings de las primeras dos componentes:")
print(loadings[:, :2])

# Correlaciones entre variables originales y componentes principales
correlations = loadings

# Gráfico de correlaciones
plt.figure(figsize=(6,6))
plt.scatter(correlations[:, 0], correlations[:, 1], color='blue')
for i, txt in enumerate(datos.columns):
    plt.annotate(txt, (correlations[i, 0], correlations[i, 1]), fontsize=12, color='blue')
plt.axhline(0, linestyle='dashed', color='gray')
plt.axvline(0, linestyle='dashed', color='gray')
plt.title("Correlaciones entre variables y componentes principales")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.grid()
plt.show()

# Scores (valores de las unidades muestrales en las PCs)
pcs_scores = pca.transform(datos_scaled)
print("Primeros 6 valores de los scores en las primeras 4 PCs:")
print(pcs_scores[:6, :4])

# Gráfico de scores
plt.figure(figsize=(8,6))
plt.scatter(pcs_scores[:, 0], pcs_scores[:, 1], color='blue', alpha=0.5)
for i, txt in enumerate(datos.index):
    plt.annotate(txt, (pcs_scores[i, 0], pcs_scores[i, 1]), fontsize=8)
plt.axhline(0, linestyle='dashed', color='gray')
plt.axvline(0, linestyle='dashed', color='gray')
plt.title("Scores de las primeras dos PCs")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.grid()
plt.show()

# Boxplot de scores
plt.figure(figsize=(8,6))
plt.boxplot(pcs_scores, patch_artist=True, boxprops=dict(facecolor='lightblue'))
plt.title("Boxplot de los Scores de PCA")
plt.show()

# Biplot
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(pcs_scores[:, 0], pcs_scores[:, 1], alpha=0.5, label='Observaciones')
for i, var in enumerate(datos.columns):
    ax.arrow(0, 0, correlations[i, 0]*2, correlations[i, 1]*2, color='r', alpha=0.5)
    ax.text(correlations[i, 0]*2, correlations[i, 1]*2, var, color='r', fontsize=12)
ax.axhline(0, linestyle='dashed', color='gray')
ax.axvline(0, linestyle='dashed', color='gray')
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Biplot de PCA")
plt.legend()
plt.grid()
plt.show()
