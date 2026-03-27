# -*- coding: utf-8 -*-
"""
Created on Sun Mar 23 14:09:44 2025

@author: goess
"""

"""
Tarea 1: generar un modelo de clasificación usando regresión logística
"""
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pandas as pd



# Cargar datos
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

# Unir X e y en un único DataFrame si lo necesitas todo junto
df = pd.concat([X, y], axis=1)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entrenar modelo
model = LogisticRegression(penalty = 'l2',C = 0.001, max_iter=1000)
model.fit(X_train, y_train)

# Predecir probabilidades
probs = model.predict_proba(X_test)
"""
Que es el valor de C, este termino se conoce como coeficiente de regularización
Nos permite ajustar el modelo en terminos de sesgo-varianza.

Cuando C es grande le permitimos mas al modelo a sobre ajustar, un valor grande
de C puede ser 100. - sesgo, + varianza implica sobreajuste 

Cuando C es pequeño el modelo no se ajusta tanto a los datos de entrenamiento,
por lo tanto sufrimos menos de overfitting, + sesgo , - varianza, 
"""


"""
Tarea 2:
"""
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, classification_report

# Predecimos etiquetas (no probabilidades)
#umbral = 0.8
#y_pred = probs[:,0] < umbral
y_pred = model.predict(X_test)


# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
print("Matriz de confusión:\n", cm)

# Otras métricas
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print(f'Accuracy: {accuracy:.2f}')
print(f'Precision: {precision:.2f}')
print(f'Recall: {recall:.2f}')
print(f'F1-score: {2*accuracy*precision/(precision+recall)}')

"""
Es fundamental que el alumno entienda la diferencia entre estas métricas
"""


"""
Tarea 3: Calcular log-verosimilitud con log_loss
"""
from sklearn.metrics import log_loss
# Entrenar modelo base
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predecir probabilidades para ambas clases
probs = model.predict_proba(X_test)

# Calcular log-verosimilitud total (negando el log_loss promedio y multiplicando por n)
ll = -log_loss(y_test, probs) * len(y_test)
print(f'Log-verosimilitud: {ll:.2f}')

"""
Tarea 4: Comparar modelos con distinta regularización usando log_loss
"""

# Regularización fuerte (C pequeño) y débil (C grande)
model_strong = LogisticRegression(C= 0.01, max_iter=1000)
model_weak = LogisticRegression(C = 100, max_iter=1000)

model_strong.fit(X_train, y_train)
model_weak.fit(X_train, y_train)

# Predecir probabilidades completas
probs_strong = model_strong.predict_proba(X_test)
probs_weak = model_weak.predict_proba(X_test)

# Calcular log-verosimilitud total
ll_strong = -log_loss(y_test, probs_strong) * len(y_test)
ll_weak = -log_loss(y_test, probs_weak) * len(y_test)

print(f'Log-verosimilitud (Regularización fuerte): {ll_strong:.2f}')
print(f'Log-verosimilitud (Regularización débil): {ll_weak:.2f}')

"""
Tarea 5: Crear un modelo ACP
"""
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np


# Aplicar PCA con datos estandarizados
scaler = StandardScaler()
datos_scaled = scaler.fit_transform(X)

pca = PCA()
pca.fit(datos_scaled)

pcs_scores = pca.transform(datos_scaled)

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

# usar las 10 primeras variables, acumulan el 95% de la varianza de la muestra
X = pcs_scores[:,:9]

# vuelvo a splitear los datos


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Regularización fuerte (C pequeño) y débil (C grande)
model_strong = LogisticRegression(C= 0.01, max_iter=1000)
model_weak = LogisticRegression(C = 100, max_iter=1000)

model_strong.fit(X_train, y_train)
model_weak.fit(X_train, y_train)

# Predecir probabilidades completas
probs_strong = model_strong.predict_proba(X_test)
probs_weak = model_weak.predict_proba(X_test)

# Calcular log-verosimilitud total
ll_strong = -log_loss(y_test, probs_strong) * len(y_test)
ll_weak = -log_loss(y_test, probs_weak) * len(y_test)

print(f'Log-verosimilitud (Regularización fuerte): {ll_strong:.2f}')
print(f'Log-verosimilitud (Regularización débil): {ll_weak:.2f}')

"""
Tarea 6: Crear un modelo usando selección de variables
"""

from sklearn.feature_selection import SelectKBest, f_classif, RFECV

# Volvemos a cargar el df de X 
X = pd.DataFrame(data.data, columns=data.feature_names)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



# -----------------------------------
# 🔹 MÉTODO 1: SelectKBest (con f_classif)
# -----------------------------------
k = 10  # número de features a seleccionar
select_kbest = SelectKBest(score_func=f_classif, k=k)
X_train_kbest = select_kbest.fit_transform(X_train, y_train)
X_test_kbest = select_kbest.transform(X_test)

selected_features_kbest = X.columns[select_kbest.get_support()]



print("🔹 SelectKBest:")
print("  - Features seleccionadas:", list(selected_features_kbest))

# Entrenar modelo
model = LogisticRegression(C = 0.001, max_iter=1000)
model.fit(X_train_kbest, y_train)

# Predecir probabilidades
probs = model.predict_proba(X_test_kbest)

# Calcular log-verosimilitud total (negando el log_loss promedio y multiplicando por n)
ll = -log_loss(y_test, probs) * len(y_test)
print(f'Log-verosimilitud: {ll:.2f}')

# -----------------------------------
# 🔹 MÉTODO 2: RFECV (con Logistic Regression)
# -----------------------------------

model_base = LogisticRegression(C = 0.001,max_iter=10000)
rfecv = RFECV(estimator=model_base, cv=5, scoring='accuracy')
rfecv.fit(X_train, y_train)

X_train_rfecv = rfecv.transform(X_train)
X_test_rfecv = rfecv.transform(X_test)

selected_features_rfecv = X.columns[rfecv.support_]

print("🔹 SelectKBest:")
print("  - Features seleccionadas:", list(selected_features_kbest))

# Entrenar modelo
model = LogisticRegression(C = 0.001, max_iter=1000)
model.fit(X_train_rfecv, y_train)

# Predecir probabilidades
probs = model.predict_proba(X_test_rfecv)

# Calcular log-verosimilitud total (negando el log_loss promedio y multiplicando por n)
ll = -log_loss(y_test, probs) * len(y_test)
print(f'Log-verosimilitud: {ll:.2f}')


"""
Tarea 7: Modelo de feature selection + ACP
"""

# Cargo de nuevo la X
X = pd.DataFrame(data.data, columns=data.feature_names)



# estandarizo los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)



# hago el split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)



# Aplicamos feature selection
model_base = LogisticRegression(C = 0.1, max_iter=10000)
rfecv = RFECV(estimator=model_base, cv=5, scoring='accuracy')
rfecv.fit(X_train, y_train)

X_train_rfecv = rfecv.transform(X_train)
X_test_rfecv = rfecv.transform(X_test)


# 2º Aplicamos ACP

pca = PCA()
pca.fit(X_train_rfecv)

pcs_scores_train = pca.transform(X_train_rfecv)
pcs_scores_test = pca.transform(X_test_rfecv)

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


# usar las 2 primeras variables, acumulan el 99 % 
pcs_scores_train = pcs_scores_train[:,:1]
pcs_scores_test = pcs_scores_test[:,:1]

# Entrenar modelo
model = LogisticRegression(C = 0.1, max_iter=1000)
model.fit(pcs_scores_train, y_train)

# Predecir probabilidades
probs = model.predict_proba(pcs_scores_test)


# Calcular log-verosimilitud total (negando el log_loss promedio y multiplicando por n)
ll = -log_loss(y_test, probs) * len(y_test)
print(f'Log-verosimilitud: {ll:.2f}')