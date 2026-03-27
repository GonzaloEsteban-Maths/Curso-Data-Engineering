# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 09:51:39 2026

@author: Usuario
"""
# importaciones

import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.naive_bayes import GaussianNB, BernoulliNB, CategoricalNB
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    precision_score,
    roc_curve,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from scipy.special import softmax


"""
Cargar el conjunto de datos
"""

titanic = sns.load_dataset("titanic")

"""
Limpiar el conjunto de datos
"""

# Cargar datos
df = sns.load_dataset("titanic")

# Filtramos algunas columnas
df = df[[
    "survived",
    "sex",
    "alone",
    "adult_male",
    "pclass",
    "embarked",
    "who",
    "age",
    "fare",
    "sibsp",
    "parch"
]]

# Eliminar filas con demasiada información faltante en variables importantes
df = df.dropna(subset=["embarked", "age", "fare"])

# Dicotomicas
df["sex"] = df["sex"].map({"male": 0, "female": 1})
df["alone"] = df["alone"].astype(int) # por ser booleanas
df["adult_male"] = df["adult_male"].astype(int) # por ser booleanas


# Categóricas 
encoder = OrdinalEncoder()
df[["embarked", "who", "pclass"]] = encoder.fit_transform(df[["embarked", "who", "pclass"]])

# 
print(df.isnull().sum())

"""
Separar en X y en Y
"""

X = df.drop(columns = 'survived')
y = df[['survived']]


"""
Separar Train test y separar X
"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

X_dic_train = X_train[['sex', 'alone', 'adult_male']]
X_dic_test = X_test[['sex', 'alone', 'adult_male']]

X_cat_train = X_train[['pclass', 'embarked', 'who', 'sibsp', 'parch']]
X_cat_test = X_test[['pclass', 'embarked', 'who', 'sibsp', 'parch']]

X_num_train = X_train[['age', 'fare']]
X_num_test = X_test[['age', 'fare']]


'''
Funcion de reporte de clasificacion
'''
def reporte_clasificacion(y_test, y_hat, y_score):
    """
    Devuelve e imprime:
    - Matriz de confusión
    - Accuracy
    - Recall
    - Precision
    - Curva ROC
    - AUC

    Parámetros:
    y_test  : valores reales
    y_hat   : clases predichas
    y_score : probabilidades estimadas para la clase positiva
    """

    # Por si y_test viene como DataFrame de una sola columna
    if hasattr(y_test, "values"):
        y_test = y_test.values.ravel()

    # Métricas
    matriz = confusion_matrix(y_test, y_hat)
    accuracy = accuracy_score(y_test, y_hat)
    recall = recall_score(y_test, y_hat)
    precision = precision_score(y_test, y_hat)
    auc = roc_auc_score(y_test, y_score)

    # Curva ROC
    fpr, tpr, thresholds = roc_curve(y_test, y_score)

    # Mostrar resultados
    print("Matriz de confusión:")
    print(matriz)
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"AUC: {auc:.4f}")

    # Gráfico ROC
    plt.figure(figsize=(6,4))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Curva ROC")
    plt.legend()
    plt.show()
    
    
    # Heatmap
    plt.figure(figsize=(6, 4))
    sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicción')
    plt.ylabel('Valor real')
    plt.title('Matriz de confusión')
    plt.show()

    # Devolver resultados por si los quieres guardar
    return {
        "matriz_confusion": matriz,
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "auc": auc,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds
    }


'''
Predicciones usando GaussianNB
'''
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB

escalador = StandardScaler()
X_num_train = escalador.fit_transform(X_num_train)
X_num_test = escalador.transform(X_num_test)

gnb = GaussianNB()
gnb.fit(X_num_train, y_train)

y_score_gnb = gnb.predict_proba(X_num_test)
y_hat_gnb = gnb.predict(X_num_test)

reporte_clasificacion(y_test, y_hat_gnb, y_score_gnb[:, 1])

'''
Predicciones usando BernuilliNB
'''
bnb = BernoulliNB()
bnb.fit(X_dic_train, y_train)
y_score_bnb = bnb.predict_proba(X_dic_test)
y_hat_bnb = bnb.predict(X_dic_test)


reporte_clasificacion(y_test, y_hat_bnb, y_score_bnb[:,1])


"""
Predicciones usando categoricalNB
"""

cnb = CategoricalNB()
cnb.fit(X_cat_train, y_train)
y_score_cnb = cnb.predict_proba(X_cat_test)
y_hat_cnb = cnb.predict(X_cat_test)


reporte_clasificacion(y_test, y_hat_cnb, y_score_cnb[:,1])



"""
Generacion de un modelo mixto
"""
# Partiendo de la base de que ya tengo 3 modelos gnb ,bnb y cnb

log_joint_g    = gnb.predict_joint_log_proba(X_num_test)   #  log P(y) + log P(cont|y)
log_likelihood_b = bnb.predict_log_proba(X_dic_test)       #  log P(y) + log P(cont|y)
log_likelihood_c = cnb.predict_log_proba(X_cat_test)       #  log P(y) + log P(cont|y)
log_prior        = np.log(gnb.class_prior_)                #  log P(y) — lo sumamos sólo una vez



log_combined = log_joint_g + log_likelihood_b + log_likelihood_c - 2 * log_prior

proba_mix = softmax(log_combined, axis=1)
y_scores = proba_mix[:, 1]
y_pred_mix = np.argmax(log_combined, axis=1)


reporte_clasificacion(y_test, y_pred_mix, y_scores)





