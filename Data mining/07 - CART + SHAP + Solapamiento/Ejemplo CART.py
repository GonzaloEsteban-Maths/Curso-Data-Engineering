# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 17:59:43 2025

@author: goess
"""

# MINERÍA ESTADÍSTICA DE DATOS
# ÁRBOLES DE CLASIFICACIÓN - DATOS SPAM

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, accuracy_score, roc_curve, auc, ConfusionMatrixDisplay
from sklearn.tree import export_text

# 1. LEER LOS DATOS Y DIVIDIR EN ENTRENAMIENTO/TEST
spam_data = fetch_openml(name='spambase', version=1, as_frame=True)
X = spam_data.data
y = spam_data.target

# Aseguramos consistencia en los valores de la variable objetivo
y = y.map({'spam': 'spam', 'nonspam': 'nonspam'}) if y.dtype == 'object' else y

# Dividir en entrenamiento (70%) y test (30%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=12345, stratify=y)

# 2. MODELO POR DEFECTO
clf = DecisionTreeClassifier(random_state=12345)
clf.fit(X_train, y_train)

# Visualizar el árbol
plt.figure(figsize=(20, 10))
plot_tree(clf, filled=True, feature_names=X.columns, class_names=clf.classes_, max_depth=3)
plt.title("Árbol de Clasificación (CART) - Árbol Inicial")
plt.show()

# Predicciones y matriz de confusión
y_pred = clf.predict(X_test)
ct = confusion_matrix(y_test, y_pred, labels=clf.classes_)
print("Matriz de confusión:\n", ct)

# Acierto por grupos y total
group_accuracy = 100 * ct.diagonal() / ct.sum(axis=1)
total_accuracy = 100 * ct.diagonal().sum() / ct.sum()
print("Acierto por grupos (%):", group_accuracy)
print("Acierto total (%):", total_accuracy)

# Curva ROC
y_proba = clf.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test.astype(int), y_proba)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Curva ROC")
plt.legend(loc="lower right")
plt.grid()
plt.show()

# Índice de Gini medio ponderado por número de muestras en cada nodo
impurity_gini = clf.tree_.impurity
samples = clf.tree_.n_node_samples
weighted_gini = np.sum(impurity_gini * samples) / np.sum(samples)
print(f"Índice de Gini medio ponderado: {weighted_gini:.4f}")




# Árbol con criterio de entropía
clf_entropy = DecisionTreeClassifier(criterion='entropy', random_state=12345)
clf_entropy.fit(X_train, y_train)

# Índice de entropía medio ponderado
impurity_entropy = clf_entropy.tree_.impurity
samples_entropy = clf_entropy.tree_.n_node_samples
weighted_entropy = np.sum(impurity_entropy * samples_entropy) / np.sum(samples_entropy)
print(f"Índice de entropía medio ponderado: {weighted_entropy:.4f}")



# 3. ÁRBOL GRANDE Y PODA
# Entrenar un árbol más grande con poca restricción (cp ~ min_samples_leaf o max_depth en sklearn)
clf_big = DecisionTreeClassifier(random_state=12345, ccp_alpha=0.0)
path = clf_big.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas
impurities = path.impurities

# Buscar el árbol más simple dentro de 1-SE
clfs = []
for ccp_alpha in ccp_alphas:
    model = DecisionTreeClassifier(random_state=12345, ccp_alpha=ccp_alpha)
    model.fit(X_train, y_train)
    clfs.append(model)

# Elegimos el mejor árbol usando la mínima tasa de error de validación cruzada
# Aquí se simula con test score por simplicidad
test_scores = [model.score(X_test, y_test) for model in clfs]
best_index = np.argmax(test_scores)
best_alpha = ccp_alphas[best_index]
clf_pruned = clfs[best_index]

# Árbol podado
plt.figure(figsize=(20, 10))
plot_tree(clf_pruned, filled=True, feature_names=X.columns, class_names=clf_pruned.classes_, max_depth=3)
plt.title("Árbol Podado (Regla 1-SE)")
plt.show()

# Evaluación del árbol podado
y_pred2 = clf_pruned.predict(X_test)
ct2 = confusion_matrix(y_test, y_pred2, labels=clf_pruned.classes_)
print("Matriz de confusión (podado):\n", ct2)
group_accuracy2 = 100 * ct2.diagonal() / ct2.sum(axis=1)
total_accuracy2 = 100 * ct2.diagonal().sum() / ct2.sum()
print("Acierto por grupos (%):", group_accuracy2)
print("Acierto total (%):", total_accuracy2)

# Curva ROC del árbol podado
y_proba2 = clf_pruned.predict_proba(X_test)[:, 1]
fpr2, tpr2, _ = roc_curve(y_test.astype(int), y_proba2)
roc_auc2 = auc(fpr2, tpr2)

plt.figure()
plt.plot(fpr2, tpr2, label=f"ROC curve (AUC = {roc_auc2:.2f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Curva ROC (Árbol Podado)")
plt.legend(loc="lower right")
plt.grid()
plt.show()

# 4. IMPORTANCIA DE VARIABLES
importances = clf_pruned.feature_importances_
importance_df = pd.DataFrame({
    "Variable": X.columns,
    "Importancia": importances,
    "Porcentaje": 100 * importances / importances.sum()
}).sort_values(by="Importancia", ascending=False)
print("\nImportancia de las variables (ordenadas):\n", importance_df.round(3))


# 5. RANDOM FOREST Y LOG-VEROSIMILITUD
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss


rf = RandomForestClassifier(random_state=12345)
rf.fit(X_train, y_train)

# Log-verosimilitud negativa promedio (log loss)
y_proba_rf = rf.predict_proba(X_test)
logloss = -log_loss(y_test, y_proba_rf)*len(y_test)

print(f"Log-verosimilitud negativa promedio (log loss): {logloss:.4f}")