# -*- coding: utf-8 -*-
"""
Ejemplo de selección de variables
"""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif, RFECV



data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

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


# -----------------------------------
# 🔹 MÉTODO 2: RFECV (con Logistic Regression)
# -----------------------------------
model_base = LogisticRegression(max_iter=10000)
rfecv = RFECV(estimator=model_base, cv=5, scoring='accuracy')
rfecv.fit(X_train, y_train)

X_train_rfecv = rfecv.transform(X_train)
X_test_rfecv = rfecv.transform(X_test)

selected_features_rfecv = X.columns[rfecv.support_]



print("\n🔹 RFECV:")
print("  - Features seleccionadas:", list(selected_features_rfecv))
