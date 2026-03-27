# -*- coding: utf-8 -*-
"""
Tarea 1: Cargar y entender el codigo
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


"""
Tarea 2: Hacer el mismo ejemplo sin normalizar las variables, sacar conclusiones:
"""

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

# # Aplicar PCA con datos estandarizados
# scaler = StandardScaler()
# datos_scaled = scaler.fit_transform(datos)

pca = PCA()
pca.fit(datos)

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
pcs_scores = pca.transform(datos)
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
"""
Conclusiones:
    Como la variable assault muestra una varianza grande en una escala mayor al
    resto de variables, al realizar el analisis de componentes principales,
    sin normalizar los datos, la carga de la variable assault "se come" al 
    resto de variables.
    
    Además,al no estar normalizadas las variables, los scores no captan 
    la variabilidad de la muestra y devuelve siempre el mismo valor
"""



"""
Tarea 3: Análsis de PCA + MLR
"""


## Lectura de datos ##
file_path = r"C:\Users\Usuario\Mi unidad\Laner alumnos - DATA ENGINEERING\02 - Data mining\05 - PCA\Auto.txt"
datos = pd.read_csv(file_path, sep=",", decimal=".")


# Guardar la columna origin para colorear después
origin_labels = datos["origin"]

# Dropeamos las columnas de name y origin ya que son variables categoricas
datos = datos.drop(columns = ["name","origin"])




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

# reservamos la variable mpg para predecir
Y = datos_scaled[:,0]
X = datos_scaled[:,1:]


pca = PCA()
pca.fit(X)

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
for i, txt in enumerate(datos.drop(columns = "mpg").columns):
    plt.annotate(txt, (correlations[i, 0], correlations[i, 1]), fontsize=12, color='blue')
plt.axhline(0, linestyle='dashed', color='gray')
plt.axvline(0, linestyle='dashed', color='gray')
plt.title("Correlaciones entre variables y componentes principales")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.grid()
plt.show()

# Scores (valores de las unidades muestrales en las PCs)
pcs_scores = pca.transform(X)
print("Primeros 6 valores de los scores en las primeras 4 PCs:")
print(pcs_scores[:6, :4])

# Gráfico de scores
plt.figure(figsize=(8,6))
plt.scatter(pcs_scores[:, 0], pcs_scores[:, 1], color='blue', alpha=0.5)
for i, txt in enumerate(datos.drop(columns = "mpg").index):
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
for i, var in enumerate(datos.drop(columns = "mpg").columns):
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

# Asignar colores según la variable origin
unique_origins = origin_labels.unique()
colormap = plt.cm.get_cmap("viridis", len(unique_origins))
colors = {origin: colormap(i) for i, origin in enumerate(unique_origins)}
color_values = [colors[origin] for origin in origin_labels]

# Gráfico de scores con colores
plt.figure(figsize=(8, 6))
for origin in unique_origins:
    idx = origin_labels == origin
    plt.scatter(pcs_scores[idx, 0], pcs_scores[idx, 1], 
                color=colors[origin], alpha=0.5, label=f"Origin {origin}")

plt.axhline(0, linestyle='dashed', color='gray')
plt.axvline(0, linestyle='dashed', color='gray')
plt.title("Scores de las primeras dos PCs (Coloreado por Origin)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.grid()
plt.show()

"""
Crear un modelo MLR usando las PC y el K-fold
"""

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, train_test_split
import numpy as np

from sklearn.metrics import r2_score, mean_squared_error



# Dividir los datos en entrenamiento y prueba
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.15, random_state=42)

# Definir el número de pliegues
k = 10
kf = KFold(n_splits=k, shuffle=True, random_state=42)


# Listas para almacenar las métricas de cada pliegue
r2_scores = []
mse_scores = []
minimo = 2155854



# Crear los pliegues y recorrerlos en un bucle
for fold, (train_index, test_index) in enumerate(kf.split(X_train), 1):
    # Separar los datos en entrenamiento y test para este pliegue
    X_train_fold, X_test_fold = X_train[train_index,:], X_train[test_index,:]
    Y_train_fold, Y_test_fold = Y_train[train_index], Y_train[test_index]

    # Crear y entrenar el modelo de Regresión Lineal Múltiple
    mlr_model = LinearRegression()
    mlr_model.fit(X_train_fold, Y_train_fold)

    # Hacer predicciones en el conjunto de test del pliegue actual
    Y_test_pred = mlr_model.predict(X_test_fold)

    # Calcular R² y MSE
    r2 = r2_score(Y_test_fold, Y_test_pred)
    mse = mean_squared_error(Y_test_fold, Y_test_pred)


    # Guardar métricas
    r2_scores.append(r2)
    mse_scores.append(mse)

    # guardar mi modelo mvp

    if mse < minimo:
      model_mvp = mlr_model
      minimo = mse

    # Mostrar información sobre la división actual y las métricas obtenidas
    print(f"Pliegue {fold}: Tamaño entrenamiento = {len(train_index)}, Tamaño test = {len(test_index)}, R² = {r2:.4f}, MSE = {mse:.4f}")

# Calcular la media y desviación estándar de los R² y MSE obtenidos
cv_mean_r2 = np.mean(r2_scores)
cv_std_r2 = np.std(r2_scores)
cv_mean_mse = np.mean(mse_scores)
cv_std_mse = np.std(mse_scores)

print(f"\nPromedio R²: {cv_mean_r2:.4f} ± {cv_std_r2:.4f}")
print(f"Promedio MSE: {cv_mean_mse:.4f} ± {cv_std_mse:.4f}")







from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, median_absolute_error

# Hacer predicciones en el conjunto de test final
Y_test_pred = mlr_model.predict(X_test)

# Calcular métricas de evaluación
r2 = r2_score(Y_test, Y_test_pred)
mse = mean_squared_error(Y_test, Y_test_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(Y_test, Y_test_pred)
med_ae = median_absolute_error(Y_test, Y_test_pred)
mape = np.mean(np.abs((Y_test - Y_test_pred) / Y_test_pred)) * 100  # MAPE en %

# Imprimir métricas
print(f"R² Score: {r2:.4f}")
print(f"MSE (Error Cuadrático Medio): {mse:.4f}")
print(f"RMSE (Raíz del MSE): {rmse:.4f}")
print(f"MAE (Error Absoluto Medio): {mae:.4f}")
print(f"Mediana del Error Absoluto: {med_ae:.4f}")
print(f"MAPE (Error Porcentual Absoluto Medio): {mape:.2f}%")




"""
Hacerlo sin usar la funcion Kfold

"""

