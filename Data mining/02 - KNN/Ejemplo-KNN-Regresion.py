# Importar librerías necesarias
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Generar datos ficticios
np.random.seed(42)
X = np.random.rand(100, 1) * 10  # Valores entre 0 y 10
y = 2.5 * X.flatten() + np.random.randn(100) * 2  # Relación lineal con ruido

# Convertir a DataFrame para visualizar mejor
df = pd.DataFrame({'Horas de Estudio': X.flatten(), 'Calificación': y})

# Visualizar los datos
plt.scatter(df['Horas de Estudio'], df['Calificación'], color='blue', alpha=0.5)
plt.xlabel("Horas de Estudio")
plt.ylabel("Calificación")
plt.title("Datos Generados para k-NN Regresión")
plt.show()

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

print(f"Error cuadrático medio (MSE): {mse:.2f}")
print(f"Coeficiente de determinación (R²): {r2:.2f}")

# Visualizar la regresión
plt.scatter(X_test, y_test, color='blue', label="Datos reales", alpha=0.5)
plt.scatter(X_test, y_pred, color='red', label="Predicciones", alpha=0.5)
plt.xlabel("Horas de Estudio")
plt.ylabel("Calificación")
plt.title("Predicción de k-NN Regresión")
plt.legend()
plt.show()
