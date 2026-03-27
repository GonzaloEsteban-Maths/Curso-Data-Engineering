###########################################################################
#            TAREA 1: CARGAR Y EXPLORAR LOS DATOS (CREDIT-G)              #
# ----------------------------------------------------------------------- #
#  - Carga de dataset desde OpenML                                        #
#  - Análisis de dimensiones, tipos y estadísticas                        #
#  - EDA: Correlación, Outliers y Limpieza                                #
#  - Preprocesamiento: Codificación de variables                          #
#  - Partición del dataset (70% Train / 30% Test)                         #
###########################################################################

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.metrics import confusion_matrix, accuracy_score, roc_curve, auc, ConfusionMatrixDisplay,classification_report



credit = fetch_openml(name='credit-g', version=1, as_frame=True)
X = credit.data
y = credit.target
X.info()


print(f"Las dimensiones del data set son {X.shape}")
print("No hay valores nulos")

descriptiva = X.describe().T
print(descriptiva[['mean','std']])

print("Análisis de outlaiers:")
scaler = StandardScaler()
sns.boxplot(scaler.fit_transform(X[descriptiva.index]))
plt.show()

print("Análisis de correlaciones")
mat_corr = X[descriptiva.index].corr()

sns.heatmap(mat_corr)
plt.show()



# Convertir variable dicotómica con LabelEncoder (o map)
X['employment'] = X['employment'].map({'unemployed': 0 ,  '<1':0.5,'1<=X<4':2.5,'4<=X<7':5.5,'>=7':8.5}).astype(float)
X['checking_status'] = X['checking_status'].map({'no checking': -100 ,  '<0':0,'0<=X<200':100,'>=200':300}).astype(int)

onehot_encoder = OneHotEncoder(sparse_output=False) 
nominal_encoded = onehot_encoder.fit_transform(X[['credit_history']])
X['credit_history_1'] = nominal_encoded[:,0]
X['credit_history_2'] = nominal_encoded[:,1]
X['credit_history_3'] = nominal_encoded[:,2]
X['credit_history_4'] = nominal_encoded[:,3]
X['credit_history_5'] = nominal_encoded[:,4]
X = X.drop(columns = ['credit_history'])

nominal_encoded = onehot_encoder.fit_transform(X[['purpose']])
X['purpose_1'] = nominal_encoded[:,0]
X['purpose_2'] = nominal_encoded[:,1]
X['purpose_3'] = nominal_encoded[:,2]
X['purpose_4'] = nominal_encoded[:,3]
X['purpose_5'] = nominal_encoded[:,4]
X['purpose_6'] = nominal_encoded[:,5]
X['purpose_7'] = nominal_encoded[:,6]
X['purpose_8'] = nominal_encoded[:,7]
X['purpose_9'] = nominal_encoded[:,8]
X['purpose_10'] = nominal_encoded[:,9]
X = X.drop(columns = ['purpose'])


X['savings_status'] = X['savings_status'].map({'no known savings':-1,'<100': 50 ,  '100<=X<500':300,'500<=X<1000':750,'>=1000':1300}).astype(int)


nominal_encoded = onehot_encoder.fit_transform(X[['personal_status']])
X['personal_status_1'] = nominal_encoded[:,0]
X['personal_status_2'] = nominal_encoded[:,1]
X['personal_status_3'] = nominal_encoded[:,2]
X['personal_status_4'] = nominal_encoded[:,3]

X = X.drop(columns = ['personal_status'])

nominal_encoded = onehot_encoder.fit_transform(X[['property_magnitude']])
X['property_magnitude_1'] = nominal_encoded[:,0]
X['property_magnitude_2'] = nominal_encoded[:,1]
X['property_magnitude_3'] = nominal_encoded[:,2]
X['property_magnitude_4'] = nominal_encoded[:,3]


X = X.drop(columns = ['property_magnitude'])

nominal_encoded = onehot_encoder.fit_transform(X[['other_payment_plans']])
X['other_payment_plans_1'] = nominal_encoded[:,0]
X['other_payment_plans_2'] = nominal_encoded[:,1]
X['other_payment_plans_3'] = nominal_encoded[:,2]


X = X.drop(columns = ['other_payment_plans'])


ordinal_encoder = OrdinalEncoder(categories=[['none', 'co applicant','guarantor']])  
X['other_parties'] = ordinal_encoder.fit_transform(X[['other_parties']])

ordinal_encoder = OrdinalEncoder(categories=[['for free', 'rent', 'own']])  
X['housing'] = ordinal_encoder.fit_transform(X[['housing']])



ordinal_encoder = OrdinalEncoder(categories=[['unemp/unskilled non res', 'unskilled resident', 'skilled','high qualif/self emp/mgmt']])  
X['job'] = ordinal_encoder.fit_transform(X[['job']])

X['own_telephone'] = X['own_telephone'].map({'none':0,'yes':1 }).astype(int)
X['foreign_worker'] = X['foreign_worker'].map({'no':0,'yes':1 }).astype(int)


# Codificamos la variable predictora
y = pd.DataFrame(y)
y['class'] = y['class'].map({'bad':0,'good':1 }).astype(int)



### Separar en conjunto test y entrennamiento
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=12345, stratify=y)



###########################################################################
#            TAREA 2: ENTRENAR UN ÁRBOL DE CLASIFICACIÓN BASE            #
# ----------------------------------------------------------------------- #
#  - Instancia de DecisionTreeClassifier (Parámetros por defecto)         #
#  - Visualización del modelo mediante plot_tree (max_depth=3)            #
#  - Entrenamiento alternativo utilizando criterio de 'Entropía'           #
#  - Evaluación de métricas de pureza: Índice de Gini vs. Entropía        #
###########################################################################

from sklearn.tree import DecisionTreeClassifier, plot_tree

# Árbol con indice de Gini
clf_gini= DecisionTreeClassifier()

clf_gini.fit(X_train,y_train)

# Visualizar el árbol
plt.figure(figsize=(20, 10))
plot_tree(clf_gini, filled=True, feature_names=X.columns, max_depth=3)
plt.title("Árbol de Clasificación (CART) - Árbol Inicial Gini")
plt.show()



# Árbol con inidice de entropía
clf_entropia= DecisionTreeClassifier(criterion = 'entropy')

clf_entropia.fit(X_train,y_train)

# Visualizar el árbol
plt.figure(figsize=(20, 10))
plot_tree(clf_entropia, filled=True, feature_names=X.columns, max_depth=3)
plt.title("Árbol de Clasificación (CART) - Árbol Inicial entropia")
plt.show()


# Índice de Gini medio ponderado
impurity_gini = clf_gini.tree_.impurity
samples_gini = clf_gini.tree_.n_node_samples
weighted_gini = np.sum(impurity_gini * samples_gini) / np.sum(samples_gini)
print(f"Índice de gini medio ponderado: {weighted_gini:.4f}")



# Índice de entropia medio ponderado
impurity_entropy = clf_entropia.tree_.impurity
samples_entropy = clf_entropia.tree_.n_node_samples
weighted_entropy = np.sum(impurity_entropy * samples_entropy) / np.sum(samples_entropy)
print(f"Índice de entropia medio ponderado: {weighted_entropy:.4f}")


###########################################################################
#                  TAREA 3: EVALUAR EL MODELO BASE                        #
# ----------------------------------------------------------------------- #
#  - Predicciones: Inferencia sobre el conjunto de test (30%)             #
#  - Matriz de Confusión: Evaluación de aciertos y errores                #
#  - Métricas: Accuracy total y porcentaje de acierto por clase           #
#  - Curva ROC y AUC: Análisis de la capacidad de discriminación          #
#  - Comparativa: Diagnóstico del mejor desempeño (Gini vs. Entropía)     #
###########################################################################


y_pred_gini = clf_gini.predict(X_test)
y_pred_entropia = clf_entropia.predict(X_test)


# 1. Generar el reporte de texto
reporte_gini = classification_report(y_test, y_pred_gini)
print("###########################################################")
print("   RESUMEN DE PREDICCIONES ARBOL GINI")
print("###########################################################")
print(reporte_gini)



# 1. Generar el reporte de texto
reporte_entropia = classification_report(y_test, y_pred_entropia)
print("###########################################################")
print("   RESUMEN DE PREDICCIONES ARBOL ENTROPIA")
print("###########################################################")
print(reporte_entropia)

ct = confusion_matrix(y_test, y_pred_gini)
plt.title("Matriz de confusión Gini")
sns.heatmap(ct,annot = True)
plt.show()


ct = confusion_matrix(y_test, y_pred_entropia)
plt.title("Matriz de confusión Entropia")
sns.heatmap(ct,annot = True)
plt.show()



# Curva ROC
y_proba = clf_gini.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test.astype(int), y_proba)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Curva ROC GINI")
plt.legend(loc="lower right")
plt.grid()
plt.show()



# Curva ROC
y_proba = clf_entropia.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test.astype(int), y_proba)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Curva ROC ENTROPIA")
plt.legend(loc="lower right")
plt.grid()
plt.show()

"""
Ambos árboles muestran un desempeño parecido
"""
###########################################################################
#                  TAREA 4: ENTRENAR UN ÁRBOL GRANDE                      #
# ----------------------------------------------------------------------- #
#  - Objetivo: Forzar Overfitting para análisis de sensibilidad           #
#  - Configuración: Sin podado (pruning) y profundidad ilimitada          #
###########################################################################

# Árbol con indice de Gini
clf_grande= DecisionTreeClassifier()

clf_grande.fit(X_train,y_train)

# Visualizar el árbol
plt.figure(figsize=(20, 10))
plot_tree(clf_grande, filled=True, feature_names=X.columns)
plt.title("Árbol de Clasificación (CART) - Árbol Inicial entropia")
plt.show()

###########################################################################
#            TAREA 5: ANALIZAR LA IMPORTANCIA DE LAS VARIABLES            #
# ----------------------------------------------------------------------- #
#  - Extracción: Atributo feature_importances_ del árbol "grande"         #
#  - Procesamiento: Cálculo de pesos relativos en formato porcentual      #
#  - Visualización: Tabla ordenada de mayor a mayor impacto               #
#  - Objetivo: Identificar los predictores clave del riesgo crediticio    #
###########################################################################

importances = clf_grande.feature_importances_
importance_df = pd.DataFrame({
    "Variable": X.columns,
    "Importancia": importances,
    "Porcentaje": 100 * importances / importances.sum()
}).sort_values(by="Importancia", ascending=False)
print("\nImportancia de las variables (ordenadas):\n", importance_df.round(3))
###########################################################################
#                    TAREA 6: ANÁLISIS DE SOLAPAMIENTO                    #
# ----------------------------------------------------------------------- #
#  - Selección: Filtrado de las variables con mayor feature_importance     #
#  - Visualización: Histogramas apilados o KDE por clase (Good/Bad)       #
#  - Objetivo: Evaluar la capacidad de separación visual de cada predictor#
#  - Validación: Contrastar la importancia del árbol con el solapamiento  #
###########################################################################

import scipy.stats as stats

def solapamiento(data1, data2):
    kde1 = stats.gaussian_kde(data1)  # Curva suavizada del primer grupo
    kde2 = stats.gaussian_kde(data2)  # Curva suavizada del segundo grupo
    
    # Rango común de valores para comparar las dos curvas
    x = np.linspace(min(data1.min(), data2.min()), max(data1.max(), data2.max()), 1000)
    
    # Evaluar ambas curvas en ese rango
    y1 = kde1(x)
    y2 = kde2(x)
    
    # Calcular la zona que se solapan (área común bajo las curvas)
    area = np.trapz(np.minimum(y1, y2), x)
    
    return area * 100, x, y1, y2  # Devolver porcentaje y datos para graficar



columnas_importantes = ['credit_amount','duration','checking_status','age']

df_solap = X[columnas_importantes]
df_solap['target'] = y
col = 'credit_amount'

for col in columnas_importantes:
    data1 = df_solap.loc[df_solap['target'] == 0 ,col]
    data2 = df_solap.loc[df_solap['target'] == 1 ,col]
    
    solap,x,y1,y2 = solapamiento(data1, data2)
    
    plt.figure()
    plt.plot(x, y1, label='malo')
    plt.plot(x, y2, label='bueno')
    plt.fill_between(x, np.minimum(y1, y2), color='gray', alpha=0.3)
    plt.title(f"{col} - Solapamiento: {solap:.2f}%")
    plt.xlabel(col)
    plt.ylabel("Densidad")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    
###########################################################################
#                    TAREA 7: ANÁLISIS DE VALORES SHAP                    #
# ----------------------------------------------------------------------- #
#  - Método: SHapley Additive exPlanations (Teoría de Juegos)             #
#  - Objetivo: Interpretabilidad local y global del modelo                #
#  - Visualización: Summary Plot (Impacto y distribución)                 #
#  - Análisis: Relación entre el valor de la variable y la predicción      #
###########################################################################

import shap

# Explain model predictions using SHAP
explainer = shap.Explainer(clf_grande)
shap_values = explainer(X_test)

# Visualize the first prediction's explanation with a waterfall plot
shap.plots.waterfall(shap_values[17,:,0])

shap.plots.beeswarm(shap_values[:,:,0])


shap.summary_plot(shap_values[:,:,0].values, X_test)

shap.plots.bar(shap_values[:,:,0])

shap.summary_plot(shap_values.values[:,:,0], X_test, plot_type="bar")


# Convertimos SHAP values a DataFrame
shap_df = pd.DataFrame(shap_values.values[:,:,0], columns=X_test.columns)
sns.heatmap(shap_df, cmap="coolwarm", center=0)
plt.title("SHAP Values Heatmap")
plt.xlabel("Features")
plt.ylabel("Observations")
plt.show()

###########################################################################
#               ANÁLISIS DE CLASIFICACIÓN CON RANDOM FOREST               #
# ----------------------------------------------------------------------- #
#  - Modelo: Ensamble de Árboles (Bagging)                                #
#  - Configuración: n_estimators=100 (Bosque de 100 árboles)              #
#  - Ventaja: Reducción de varianza y mayor capacidad de generalización    #
#  - Evaluación: Comparativa de Accuracy y AUC frente al árbol base        #
###########################################################################

from sklearn.ensemble import RandomForestClassifier

RF = RandomForestClassifier(n_estimators=300)

# Entrenamos el modelo
RF.fit(X_train,y_train)

# Hacemos las predicciones
y_pred_RF = RF.predict(X_test)

# Revisamos las métricas de error
# Métricas
reporte_gini = classification_report(y_test, y_pred_RF)
print("###########################################################")
print("   RESUMEN DE PREDICCIONES RF")
print("###########################################################")
print(reporte_gini)

# Matriz de confusion
ct = confusion_matrix(y_test, y_pred_entropia)
plt.title("Matriz de confusión RF")
sns.heatmap(ct,annot = True)
plt.show()

# Curva ROC
y_proba = RF.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test.astype(int), y_proba)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Curva ROC RF")
plt.legend(loc="lower right")
plt.grid()
plt.show()


# Obtengamos la tabla de importacias.
importances = RF.feature_importances_
importance_df = pd.DataFrame({
    "Variable": X.columns,
    "Importancia": importances,
    "Porcentaje": 100 * importances / importances.sum()
}).sort_values(by="Importancia", ascending=False)
print("\nImportancia de las variables (ordenadas):\n", importance_df.round(3))

# Verifiquemos con los valores de SHAP


# Explain model predictions using SHAP
explainer = shap.Explainer(RF)
shap_values = explainer(X_test)

# Visualize the first prediction's explanation with a waterfall plot
shap.plots.waterfall(shap_values[0,:,0])

shap.plots.beeswarm(shap_values[:,:,0])


shap.summary_plot(shap_values[:,:,0].values, X_test)

shap.plots.bar(shap_values[:,:,0])

shap.summary_plot(shap_values.values[:,:,0], X_test, plot_type="bar")


# Convertimos SHAP values a DataFrame
shap_df = pd.DataFrame(shap_values.values[:,:,0], columns=X_test.columns)
sns.heatmap(shap_df, cmap="coolwarm", center=0)
plt.title("SHAP Values Heatmap")
plt.xlabel("Features")
plt.ylabel("Observations")
plt.show()