# -*- coding: utf-8 -*-
"""
Created on Thu Mar 12 11:50:21 2026

@author: Usuario
"""

import numpy as np #la voy a usar para crear numeros aleatorios
import pandas as pd
import statsmodels.api as sm #la uso para crear un modelo lineal
from sklearn.linear_model import LinearRegression # mas eficiente menos estadistica, para crear el modelo lineal
from sklearn.metrics import mean_squared_error, r2_score # coeficientes para la evaluación del modelo
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# TAREA 1: CARGAR Y EXPLORAR LOS DATOS
# =============================================================================
# Instrucciones:
#   1. Descargar el dataset de ejemplo.
#   2. Cargarlo en un DataFrame de Pandas.
#   3. Visualizar las primeras filas (head) para validación inicial.
#   4. Realizar un diagnóstico de valores nulos y tipos de datos (info/stats).
# -----------------------------------------------------------------------------

df = pd.read_csv("carseats.csv")
df_raw = df.copy()
print(df.head(3))
print(df.info())

# =============================================================================
# TAREA 2: PREPARACIÓN DE DATOS (DATA PREPROCESSING)
# =============================================================================
# Instrucciones:
#   1. Definir variables: Independientes (X) y Dependiente (y).
#   2. Dividir el dataset en conjuntos de Entrenamiento (Train) y Prueba (Test).
#   3. Validar las dimensiones (shape) de los conjuntos resultantes.
#
# Configuración:
#   - Variable Dependiente (y): Sales
#   - Variables Independientes (X): CompPrice Income Advertising Population Price Age Education
# -----------------------------------------------------------------------------

from sklearn.model_selection import train_test_split

features = [
    'CompPrice', 
    'Income', 
    'Advertising', 
    'Population', 
    'Price', 
    'Age', 
    'Education'
]

X = df[features]
y = df['Sales']


X_train,X_test, y_train, y_test = train_test_split(X,y,train_size = 0.8,random_state = 1997)


print(X_train.shape[0]/len(df))


# =============================================================================
# TAREA 3: ENTRENAMIENTO DE REGRESIÓN LINEAL MÚLTIPLE (MLR)
# =============================================================================
# Instrucciones:
#   1. Crear y ajustar el modelo MLR utilizando 'statsmodels'.
#   2. Obtener los coeficientes de las variables independientes.
#   3. Interpretar el F-Statistic y su p-valor (P>F).
#   4. Evaluar el error (ej. RMSE o MAE) en el conjunto de prueba (Test).
#
# Librería principal: statsmodels.api
# -----------------------------------------------------------------------------



# --- Modelo con statsmodels ---
X_sm_train = sm.add_constant(X_train)  # Agregar intercepto
X_sm_test = sm.add_constant(X_test)  # Agregar intercepto

model_sm = sm.OLS(y_train, X_sm_train).fit()


# Resultados
print("Resultados con statsmodels:")
print(model_sm.summary())



"""
El f - estadístico es especialmente alto, y su p - valor asociado,
el que nos dice como de probable es que el modelo tenga relacion con la variable asociada
muy bajo, por lo tanto podemos concluir que el modelo tiene una alta significancia para la variable de respuesta
"""



# Evaluar el error

y_pred = model_sm.get_prediction(X_sm_test)
residuos = y_pred.predicted - y_test

RSS = np.sqrt(np.sum(residuos**2))

# =============================================================================
# TAREA 4: EVALUACIÓN DEL MODELO Y MÉTRICAS DE ERROR
# =============================================================================
# Instrucciones:
#   1. Generar predicciones (y_pred) sobre el conjunto de prueba (X_test).
#   2. Calcular métricas clave: RSS, MSE y Coeficiente de Determinación (R²).
#   3. Interpretar la calidad del modelo según la magnitud de los errores.
#
# Métricas a calcular:
#   - RSS: Residual Sum of Squares.
#   - MSE: Mean Squared Error.
#   - R-squared: Bondad de ajuste.
# -----------------------------------------------------------------------------

# 1. Generar predicciones para ambos conjuntos
y_pred_train = model_sm.predict(X_sm_train)
y_pred_test  = model_sm.predict(X_sm_test)

# 2. Calcular Residuos y RSS (Residual Sum of Squares)
residuos_train = y_train - y_pred_train
residuos_test  = y_test - y_pred_test

RSS_train = np.sum(residuos_train**2)
RSS_test  = np.sum(residuos_test**2)

# 3. Calcular MSE (Mean Squared Error)
mse_train = mean_squared_error(y_train, y_pred_train)
mse_test  = mean_squared_error(y_test, y_pred_test)

# 4. Calcular R² (Coeficiente de Determinación)
r2_train = r2_score(y_train, y_pred_train)
r2_test  = r2_score(y_test, y_pred_test)

# =============================================================================
# REPORTE FINAL DE RENDIMIENTO
# =============================================================================
print("\n" + "="*50)
print(f"{'MÉTRICA':<20} | {'TRAIN':>12} | {'TEST':>12}")
print("-" * 50)
print(f"{'RSS':<20} | {RSS_train:>12.2f} | {RSS_test:>12.2f}")
print(f"{'MSE':<20} | {mse_train:>12.2f} | {mse_test:>12.2f}")
print(f"{'R-squared (R²)':<20} | {r2_train:>12.4f} | {r2_test:>12.4f}")
print("-" * 50)


# =============================================================================
# TAREA 5: OPTIMIZACIÓN - MLR BACKWARD ELIMINATION
# =============================================================================
# Objetivo: Construir un modelo más eficiente analizando el impacto de cada variable.
#
# Instrucciones:
#   1. Evaluar p-valores: Identificar y eliminar variables no significativas.
#   2. Curvas de Complejidad: Graficar MSE (Train vs Test) vs. Número de Variables.
#   3. Diagnóstico: Identificar Overfitting según la evolución del error.
#   4. Simplificación Final: Reducir a las 2 mejores variables y generar 3D Plot.
# -----------------------------------------------------------------------------

MSE_train = []
MSE_test = []
n_variables =[]


# Paso 1: Generamos un modelo completo
# En este caso tomo las features siguientes como predictoras

features = [
    'CompPrice', 
    'Income', 
    'Advertising', 
    'Population', 
    'Price', 
    'Age', 
    'Education'
]

X = df[features]
y = df['Sales']


X_train,X_test, y_train, y_test = train_test_split(X,y,train_size = 0.8,random_state = 1997)

# --- Modelo con statsmodels ---
X_sm_train = sm.add_constant(X_train)  # Agregar intercepto
X_sm_test = sm.add_constant(X_test)  # Agregar intercepto

model_sm = sm.OLS(y_train, X_sm_train).fit()



# Inicializamos un umbral
umbral = 0.01 

while True:
    
    posicion_pvalor_maximo = np.argmax(model_sm.pvalues)
    valor_pvalor_maximo = np.max(model_sm.pvalues)
    
    if valor_pvalor_maximo > umbral:
        # Buscamos el índice donde el valor sea 20
        columna_borrar = model_sm.pvalues.index[posicion_pvalor_maximo]
        features.remove(columna_borrar)
        
        X = df[features]
        y = df['Sales']


        X_train,X_test, y_train, y_test = train_test_split(X,y,train_size = 0.8,random_state = 1997)

        # --- Modelo con statsmodels ---
        X_sm_train = sm.add_constant(X_train)  # Agregar intercepto
        X_sm_test = sm.add_constant(X_test)  # Agregar intercepto

        model_sm = sm.OLS(y_train, X_sm_train).fit()
        
        # Resultados
        print("Resultados con statsmodels:")
        print(model_sm.summary())
        
        # Generar predicciones
        y_pred_train = model_sm.predict(X_sm_train)
        y_pred_test  = model_sm.predict(X_sm_test)
        
        # 3. Calcular MSE (Mean Squared Error)
        MSE_train.append(mean_squared_error(y_train, y_pred_train))
        MSE_test.append(mean_squared_error(y_test, y_pred_test))
        n_variables.append(len(features))
        
    else:
        break
    
plt.plot(n_variables,MSE_train)
plt.plot(n_variables,MSE_test)
    
# =============================================================================
# TAREA 6: INGENIERÍA DE CARACTERÍSTICAS - VARIABLES CATEGÓRICAS
# =============================================================================
# Objetivo: Codificar variables cualitativas para mejorar la precisión del MLR.
#
# Instrucciones:
#   1. Transformación: Aplicar encoders de sklearn (OneHotEncoder / LabelEncoder) 
#      a las variables categóricas (ej. ShelveLoc, Urban, US).
#   2. Modelado: Re-entrenar el MLR integrando estas variables dicotómicas.
#   3. Evaluación: Comparar métricas ($R^2$, MSE) con los modelos previos.
#
# Pregunta de análisis:
#   ¿La inclusión de información cualitativa mejora la capacidad predictiva?
# -----------------------------------------------------------------------------

# Vamos a modificar el data set para trabajar con todas las categorias
df.info()
df['ShelveLoc']=df['ShelveLoc'].map({'Good':2,'Medium':1,'Bad': 0})
df['Urban'] = df['Urban'].map({'Yes':1,'No':0})
df['US'] = df['US'].map({'Yes':1,'No':0})


sns.pairplot(df)


MSE_train = []
MSE_test = []
n_variables =[]


# Paso 1: Generamos un modelo completo
# En este caso tomo las features siguientes como predictoras


X = df.drop(columns = 'Sales')
features = list(X.columns)
y = df['Sales']


X_train,X_test, y_train, y_test = train_test_split(X,y,train_size = 0.8,random_state = 1997)

# --- Modelo con statsmodels ---
X_sm_train = sm.add_constant(X_train)  # Agregar intercepto
X_sm_test = sm.add_constant(X_test)  # Agregar intercepto

model_sm = sm.OLS(y_train, X_sm_train).fit()



# Inicializamos un umbral
umbral = 0.01 

while True:
    
    
    posicion_pvalor_maximo = np.argmax(model_sm.pvalues)
    valor_pvalor_maximo = np.max(model_sm.pvalues)
    
    if valor_pvalor_maximo > umbral:
        # Buscamos el índice donde el valor sea 20
        columna_borrar = model_sm.pvalues.index[posicion_pvalor_maximo]
        print(columna_borrar)
        features.remove(columna_borrar)
        
        X = df[features]
        y = df['Sales']


        X_train,X_test, y_train, y_test = train_test_split(X,y,train_size = 0.8,random_state = 1997)

        # --- Modelo con statsmodels ---
        X_sm_train = sm.add_constant(X_train)  # Agregar intercepto
        X_sm_test = sm.add_constant(X_test)  # Agregar intercepto

        model_sm = sm.OLS(y_train, X_sm_train).fit()
        
        # Resultados
        print("Resultados con statsmodels:")
        print(model_sm.summary())
        
        # Generar predicciones
        y_pred_train = model_sm.predict(X_sm_train)
        y_pred_test  = model_sm.predict(X_sm_test)
        
        # 3. Calcular MSE (Mean Squared Error)
        MSE_train.append(mean_squared_error(y_train, y_pred_train))
        MSE_test.append(mean_squared_error(y_test, y_pred_test))
        n_variables.append(len(features))
        
    else:
        break
plt.figure()
plt.plot(n_variables,MSE_train)
plt.plot(n_variables,MSE_test)
plt.legend(['Train','Test'])
plt.xlim([9,6])
plt.show()

# =============================================================================
# TAREA 7: ESTUDIO DE INTERACCIONES ENTRE VARIABLES
# =============================================================================
# Objetivo: Capturar efectos combinados que no son puramente aditivos.
#
# Instrucciones:
#   1. Generación: Crear nuevas columnas de interacción (ej. $X_1 \cdot X_2$).
#   2. Modelado: Incorporar estos términos cruzados al modelo MLR.
#   3. Evaluación: Analizar si la complejidad adicional reduce el error 
#      y si los nuevos términos son estadísticamente significativos.
#
# Ejemplo:
#   - df['Price_Advertising'] = df['Price'] * df['Advertising']
# -----------------------------------------------------------------------------

df['Tanto por uno de sueldo'] = df['Price']/df['Income']
df['Gasto fijo entre beneficio marginal'] = df['Advertising']*df['Price']


MSE_train = []
MSE_test = []
n_variables =[]


# Paso 1: Generamos un modelo completo
# En este caso tomo las features siguientes como predictoras


X = df.drop(columns = 'Sales')
features = list(X.columns)
y = df['Sales']


X_train,X_test, y_train, y_test = train_test_split(X,y,train_size = 0.8,random_state = 1997)

# --- Modelo con statsmodels ---
X_sm_train = sm.add_constant(X_train)  # Agregar intercepto
X_sm_test = sm.add_constant(X_test)  # Agregar intercepto

model_sm = sm.OLS(y_train, X_sm_train).fit()



# Inicializamos un umbral
umbral = 0.01 

while True:
    
    
    posicion_pvalor_maximo = np.argmax(model_sm.pvalues)
    valor_pvalor_maximo = np.max(model_sm.pvalues)
    
    if valor_pvalor_maximo > umbral:
        # Buscamos el índice donde el valor sea 20
        columna_borrar = model_sm.pvalues.index[posicion_pvalor_maximo]
        print(columna_borrar)
        features.remove(columna_borrar)
        
        X = df[features]
        y = df['Sales']


        X_train,X_test, y_train, y_test = train_test_split(X,y,train_size = 0.8,random_state = 1997)

        # --- Modelo con statsmodels ---
        X_sm_train = sm.add_constant(X_train)  # Agregar intercepto
        X_sm_test = sm.add_constant(X_test)  # Agregar intercepto

        model_sm = sm.OLS(y_train, X_sm_train).fit()
        
        # Resultados
        print("Resultados con statsmodels:")
        print(model_sm.summary())
        
        # Generar predicciones
        y_pred_train = model_sm.predict(X_sm_train)
        y_pred_test  = model_sm.predict(X_sm_test)
        
        # 3. Calcular MSE (Mean Squared Error)
        MSE_train.append(mean_squared_error(y_train, y_pred_train))
        MSE_test.append(mean_squared_error(y_test, y_pred_test))
        n_variables.append(len(features))
        
    else:
        break
plt.figure()
plt.plot(n_variables,MSE_train)
plt.plot(n_variables,MSE_test)
plt.legend(['Train','Test'])
plt.xlim([9,6])
plt.show()


# =============================================================================
# TAREA 8: TRANSFORMACIONES NO LINEALES DE VARIABLES
# =============================================================================
# Objetivo: Modelar relaciones curvas para mejorar el ajuste del MLR.
#
# Instrucciones:
#   1. Transformación: Aplicar funciones matemáticas a variables clave:
#      - Cuadrática ($X^2$), Logarítmica ($\log X$), Raíz ($\sqrt{X}$), etc.
#   2. Integración: Añadir estas variables transformadas al modelo.
#   3. Diagnóstico: Evaluar la significancia de los nuevos términos y la 
#      homocedasticidad de los residuos.
#
# Consideraciones:
#   - log(X) es ideal para datos con mucha asimetría (skewness).
#   - X^2 captura relaciones parabólicas (U-shaped).
# -----------------------------------------------------------------------------


X = df[features].copy()

X['log_advertising'] = np.log1p(X['Advertising'])

# 3. Eliminamos la columna original para evitar multicolinealidad
X = X.drop(columns=['Advertising'])
X_train,X_test, y_train, y_test = train_test_split(X,y,train_size = 0.8,random_state = 1997)

# --- Modelo con statsmodels ---
X_sm_train = sm.add_constant(X_train)  # Agregar intercepto
X_sm_test = sm.add_constant(X_test)  # Agregar intercepto

model_sm = sm.OLS(y_train, X_sm_train).fit()


# Resultados
print("Resultados con statsmodels:")
print(model_sm.summary())