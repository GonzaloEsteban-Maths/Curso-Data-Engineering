
# ────────────────────────────────────────────────
"""            IMPORTACION DE LIBRERIAS          """
# ────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Importaciones de sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Importaciones del conjunto de datos
from sklearn.datasets import fetch_california_housing, load_wine


# Cargar un dataset de regresión: California Housing
california = fetch_california_housing()
df_regresion = pd.DataFrame(california.data, columns=california.feature_names)
df_regresion['Target'] = california.target # Variable objetivo


# Cargar un dataset de clasificación: Wine
wine = load_wine()
df_clasificacion = pd.DataFrame(wine.data, columns=wine.feature_names)
df_clasificacion['Target'] = wine.target # Variable objetivo


"""
# ##################################################
# #                                                #
# #              >>> KNN REGRESION <<<             #
# #                                                #
# #         Modelo de aprendizaje supervisado      #
# #                                                #
# ##################################################
"""

X = df_regresion.drop(columns = 'Target')
y = df_regresion['Target']

# Dividir en conjunto de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalizar las variables
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Entrenar el modelo de k-NN regresión con k=3
knn_regressor = KNeighborsRegressor(n_neighbors=3)
knn_regressor.fit(X_train_scaled, y_train)

# Hacer predicciones
y_pred = knn_regressor.predict(X_test_scaled)

# Evaluación del modelo
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Grafico de residuos
plt.plot(y_pred-y_test,'ob')
plt.axhline(0,color = 'red',linestyle = '--')
plt.show()



# ──────────────────────────────────────────────────────
"""        PROBAMOS PARA DIFERENTES valores de K     """
# ──────────────────────────────────────────────────────


K = range(1,51)
mse = []
r2 = []

for k in K:
    # Entrenar el modelo de k-NN regresión con valor k = k
    knn_regressor = KNeighborsRegressor(n_neighbors=k)
    knn_regressor.fit(X_train_scaled, y_train)
    
    # Hacer predicciones
    y_pred = knn_regressor.predict(X_test_scaled)

    # Evaluación del modelo
    mse.append(mean_squared_error(y_test, y_pred))
    r2.append(r2_score(y_test, y_pred))
    

##

# Graficamos el MSE
plt.plot(K,mse,'b--')
plt.xlabel("Numeros de vecinos")
plt.grid(True)
plt.ylabel("MSE")
plt.title("Error cuadratico medio por numero de venicos en KNN")
plt.show()

# Graficamos el R2
plt.plot(K,r2,'r--')
plt.xlabel("numero de vecinos")
plt.ylabel("R2 score")
plt.title("R2 vs numero de vecinos")
plt.grid(True)
plt.show()    
    

