# # Ejercicio de machine learning: clasificación y regresión vinícola

# Dataset sobre distintos vinos con sus características (como pueden ser la acidez, densidad...). 
# 
# El dataset proviene de la Universdad de Minho, generado por [P. Cortez](http://www3.dsi.uminho.pt/pcortez/Home.html) et al. Dicho dataset se encuentra en el [*UC Irvine Machine Learning Repository*](https://archive.ics.uci.edu/ml/index.html) ([aquí](https://archive.ics.uci.edu/ml/datasets/Wine+Quality) está disponible; pero debes usar la versión adjunta en la misma carpeta que este documento). Adjunto la descripción del dataset:
# 
# ```
# Citation Request:
#   This dataset is public available for research. The details are described in [Cortez et al., 2009]. 
#   Please include this citation if you plan to use this database:
# 
#   P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. 
#   Modeling wine preferences by data mining from physicochemical properties.
#   In Decision Support Systems, Elsevier, 47(4):547-553. ISSN: 0167-9236.
# 
#   Available at: [@Elsevier] http://dx.doi.org/10.1016/j.dss.2009.05.016
#                 [Pre-press (pdf)] http://www3.dsi.uminho.pt/pcortez/winequality09.pdf
#                 [bib] http://www3.dsi.uminho.pt/pcortez/dss09.bib
# 
# 1. Title: Wine Quality 
# 
# 2. Sources
#    Created by: Paulo Cortez (Univ. Minho), Antonio Cerdeira, Fernando Almeida, Telmo Matos and Jose Reis (CVRVV) @ 2009
#    
# 3. Past Usage:
# 
#   P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. 
#   Modeling wine preferences by data mining from physicochemical properties.
#   In Decision Support Systems, Elsevier, 47(4):547-553. ISSN: 0167-9236.
# 
#   In the above reference, two datasets were created, using red and white wine samples.
#   The inputs include objective tests (e.g. PH values) and the output is based on sensory data
#   (median of at least 3 evaluations made by wine experts). Each expert graded the wine quality 
#   between 0 (very bad) and 10 (very excellent). Several data mining methods were applied to model
#   these datasets under a regression approach. The support vector machine model achieved the
#   best results. Several metrics were computed: MAD, confusion matrix for a fixed error tolerance (T),
#   etc. Also, we plot the relative importances of the input variables (as measured by a sensitivity
#   analysis procedure).
#  
# 4. Relevant Information:
# 
#    The two datasets are related to red and white variants of the Portuguese "Vinho Verde" wine.
#    For more details, consult: http://www.vinhoverde.pt/en/ or the reference [Cortez et al., 2009].
#    Due to privacy and logistic issues, only physicochemical (inputs) and sensory (the output) variables 
#    are available (e.g. there is no data about grape types, wine brand, wine selling price, etc.).
# 
#    These datasets can be viewed as classification or regression tasks.
#    The classes are ordered and not balanced (e.g. there are munch more normal wines than
#    excellent or poor ones). Outlier detection algorithms could be used to detect the few excellent
#    or poor wines. Also, we are not sure if all input variables are relevant. So
#    it could be interesting to test feature selection methods. 
# 
# 5. Number of Instances: red wine - 1599; white wine - 4898. 
# 
# 6. Number of Attributes: 11 + output attribute
#   
#    Note: several of the attributes may be correlated, thus it makes sense to apply some sort of
#    feature selection.
# 
# 7. Attribute information:
# 
#    For more information, read [Cortez et al., 2009].
# 
#    Input variables (based on physicochemical tests):
#    1 - fixed acidity
#    2 - volatile acidity
#    3 - citric acid
#    4 - residual sugar
#    5 - chlorides
#    6 - free sulfur dioxide
#    7 - total sulfur dioxide
#    8 - density
#    9 - pH
#    10 - sulphates
#    11 - alcohol
#    Output variable (based on sensory data): 
#    12 - quality (score between 0 and 10)
# 
# 8. Missing Attribute Values: None
# ```

# Además de las 12 variables descritas, el dataset a utilizar tiene otra: si el vino es blanco o rojo. Dicho esto, los objetivos son:
# 
# 1. Separar el dataset en training y testing, con las transformaciones que se han considerado oportunas, así como selección de variables, reducción de dimensionalidad... 
# 2. Hacer un modelo capaz de clasificar lo mejor posible si un vino es blanco o rojo a partir del resto de variables.
# 3. Hacer un modelo regresor que prediga lo mejor posible la calidad de los vinos.
# 






import numpy as np
import pandas as pd
import csv
from math import sqrt 
from sklearn.preprocessing import StandardScaler


#GRAFICOS
import seaborn as sns
import matplotlib.pyplot as plt

#______________MODELOS DE CLASIFICACIÓN__________________
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.ensemble import AdaBoostClassifier 
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier



#______________MÉTRICAS DE CLASIFICACIÓN__________________

from sklearn.metrics import recall_score
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import log_loss # log-verosimilitud positiva promedio

############## MODELOS DE REGRESIÓN ##########################


from sklearn.ensemble import RandomForestRegressor 
from sklearn.linear_model import LinearRegression 
from sklearn.linear_model import Ridge ## Regularización L2
from sklearn.linear_model import Lasso  ## Regularización L1
from sklearn.linear_model import ElasticNet ## Regularización L1 + L2
from sklearn.tree import DecisionTreeRegressor 
from sklearn.ensemble import AdaBoostRegressor 
from sklearn.ensemble import GradientBoostingRegressor 
from sklearn.neural_network import MLPRegressor 

#______________MÉTRICAS DE REGRESIÓN_______________________


from sklearn.metrics import mean_absolute_error 
from sklearn.metrics import mean_squared_error 
from sklearn.metrics import r2_score 

# Codificación de variables
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
    # # ---- 1. Convertir variable ordinal con OrdinalEncoder ----
    # ordinal_encoder = OrdinalEncoder(categories=[['bad', 'medium', 'good']])  
    # df['Categoria_ordinal_encoded'] = ordinal_encoder.fit_transform(df[['Categoria_ordinal']])
    
    # # ---- 2. Convertir variable nominal con OneHotEncoder ----
    # onehot_encoder = OneHotEncoder(drop='first', sparse_output=False) 
    
    # ## IMPORTANTE, FIJATE QUE AL HABER 3 OPCIONES CREA 2 COLUMNAS
    # nominal_encoded = onehot_encoder.fit_transform(df[['Categoria_nominal']])
    # df['Nominal1'] = nominal_encoded[:,0]
    # df['Nominal2'] = nominal_encoded[:,1]
    
    
    # ---- 3. Convertir variable dicotómica con LabelEncoder (o map) ----
    # df['Categoria_dicotomica_encoded'] = df['Categoria_dicotomica'].map({'Si': 1, 'No': 0})


#FEATURE SELECTION
from sklearn.feature_selection import SelectKBest, f_classif, RFECV

# PCA
from sklearn.decomposition import PCA

# validación de modelos
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV # para calcular hiperparámetros