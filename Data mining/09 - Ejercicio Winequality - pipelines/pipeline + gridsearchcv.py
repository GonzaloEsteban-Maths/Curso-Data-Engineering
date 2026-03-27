# -*- coding: utf-8 -*-
"""
Created on Wed Mar 26 08:06:55 2025

@author: goess
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

# 1. Cargamos datos
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

# 2. Creamos el pipeline
pipeline = Pipeline([
    ('select', SelectKBest(score_func=f_classif)),
    ('scale', StandardScaler()),
    ('clf', LogisticRegression(max_iter=1000))
])

# 3. Definimos parámetros a buscar en GridSearch
param_grid = {
    'select__k': [5, 10, 15, 20],                     # diferentes k
    'clf__C': [0.01, 0.1, 1, 10],                     # regularización del modelo
    'clf__penalty': ['l2']                            # solo 'l2' si usas solver='lbfgs'
}

# 4. GridSearch
grid = GridSearchCV(pipeline, param_grid=param_grid, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)

# 5. Resultados
print("Mejores parámetros:", grid.best_params_)
print("Mejor accuracy (CV):", grid.best_score_)
print("Accuracy en test:", grid.score(X_test, y_test))
