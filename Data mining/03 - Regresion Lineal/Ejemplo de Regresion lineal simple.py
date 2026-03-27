# -*- coding: utf-8 -*-
"""
Created on Wed Mar 12 20:03:00 2025

@author: goess
"""

import numpy as np #la voy a usar para crear numeros aleatorios
import pandas as pd
import statsmodels.api as sm #la uso para crear un modelo lineal
from sklearn.linear_model import LinearRegression # mas eficiente menos estadistica, para crear el modelo lineal
from sklearn.metrics import mean_squared_error, r2_score # coeficientes para la evaluación del modelo
import matplotlib.pyplot as plt

# Generar los datos
np.random.seed(42)  # Para reproducibilidad
X = np.random.rand(100) * 10  # Variable predictora
epsilon = np.random.normal(0, 1000, 100)  # Ruido normal(0,10)
Y = 2 + 3 * X + epsilon  # Modelo lineal


Y_real = 2 + 3 * X

# Convertir a DataFrame
data = pd.DataFrame({'X': X, 'Y': Y})

# --- Modelo con statsmodels ---
X_sm = sm.add_constant(X)  # Agregar intercepto
model_sm = sm.OLS(Y, X_sm).fit()

# Resultados
print("Resultados con statsmodels:")
print(model_sm.summary())

# Otras opciones

# Predicción para X = 11 con intervalos de confianza
valor = np.array([[1, 11]])  # Agregar constante
pred_11 = model_sm.get_prediction(valor)
pred_summary = pred_11.summary_frame(alpha=0.05)

print(model_sm.summary())
print(f"Coeficientes del modelo (statsmodels): Intercepto: {model_sm.params[0]:.4f}, Pendiente: {model_sm.params[1]:.4f}")
print(f"Predicción para X = 1: {pred_summary['mean'][0]:.4f}")
print(f"Intervalo de confianza del 95%: ({pred_summary['mean_ci_lower'][0]:.4f}, {pred_summary['mean_ci_upper'][0]:.4f})")
print(f"Intervalo de predicción del 95%: ({pred_summary['obs_ci_lower'][0]:.4f}, {pred_summary['obs_ci_upper'][0]:.4f})")


# --- Modelo con sklearn ---
X_sklearn = X.reshape(-1, 1)  # Ajustar dimensiones
model_sklearn = LinearRegression().fit(X_sklearn, Y)

# Predicciones
Y_pred = model_sklearn.predict(X_sklearn)

# Cálculo de RSE (Residual Standard Error)
residuals = Y - Y_pred

RSS = np.sqrt(np.sum(residuals**2))
              
RSE = np.sqrt(RSS/(len(Y)-2))



print("\nResultados con sklearn:")
print(f"Intercepto (beta0): {model_sklearn.intercept_:.4f}")
print(f"Pendiente (beta1): {model_sklearn.coef_[0]:.4f}")
print(f"R^2: {r2_score(Y, Y_pred):.4f}")
print(f"RSE: {RSE:.4f}")




# --- Gráfica de la regresión ---
plt.scatter(X, Y, label="Datos")
plt.plot(X, Y_pred, color="red", label="Regresión lineal")
plt.plot(X, Y_real, color="green", label="Regresión lineal")
plt.xlabel("Horsepower")
plt.ylabel("MPG")
plt.legend()
plt.title("Regresión lineal: MPG vs Horsepower")
plt.show()



# --- Gráficos de diagnóstico ---
fig, axs = plt.subplots(2, 2, figsize=(10, 8))
axs[0, 0].scatter(Y_pred, residuals)
axs[0, 0].axhline(y=0, color='r', linestyle='--')
axs[0, 0].set_xlabel("Valores ajustados")
axs[0, 0].set_ylabel("Residuos")
axs[0, 0].set_title("Residuos vs Valores ajustados")

axs[0, 1].hist(residuals, bins=20, edgecolor='black')
axs[0, 1].set_title("Histograma de residuos")

sm.qqplot(residuals, line="45", fit=True, ax=axs[1, 0])
axs[1, 0].set_title("Gráfico Q-Q de residuos")

axs[1, 1].scatter(Y_pred, np.abs(residuals))
axs[1, 1].set_xlabel("Valores ajustados")
axs[1, 1].set_ylabel("|Residuos|")
axs[1, 1].set_title("Escala de localización")

plt.tight_layout()
plt.show()
