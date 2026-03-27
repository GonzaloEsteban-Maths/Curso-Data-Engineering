from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# Datasets
X_clf, y_clf = load_breast_cancer(return_X_y=True)
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

X_reg, y_reg = load_diabetes(return_X_y=True)
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# =============================================================================
# RANDOM FOREST
# =============================================================================
rf_clf = RandomForestClassifier(oob_score=True, random_state=42).fit(X_train_clf, y_train_clf)
rf_reg = RandomForestRegressor(oob_score=True, random_state=42).fit(X_train_reg, y_train_reg)

print("-- Random Forest Clasificación --")
print("Accuracy:          ", accuracy_score(y_test_clf, rf_clf.predict(X_test_clf)))
print("OOB Score:         ", rf_clf.oob_score_)
print("Feature importances:", rf_clf.feature_importances_)

perm = permutation_importance(rf_clf, X_test_clf, y_test_clf)
print("Permutation import.:", perm.importances_mean)

plot_tree(rf_clf.estimators_[0], max_depth=2)
plt.title("Random Forest - Primer árbol (clasificación)")
plt.show()

PartialDependenceDisplay.from_estimator(rf_clf, X_train_clf, features=[0, 1])
plt.title("Random Forest - Partial Dependence (clasificación)")
plt.show()

print("\n-- Random Forest Regresión --")
print("R2:                ", r2_score(y_test_reg, rf_reg.predict(X_test_reg)))
print("OOB Score:         ", rf_reg.oob_score_)
print("Feature importances:", rf_reg.feature_importances_)

# =============================================================================
# GRADIENT BOOSTING
# =============================================================================
gb_clf = GradientBoostingClassifier(random_state=42).fit(X_train_clf, y_train_clf)
gb_reg = GradientBoostingRegressor(random_state=42).fit(X_train_reg, y_train_reg)

print("\n-- Gradient Boosting Clasificación --")
print("Accuracy:          ", accuracy_score(y_test_clf, gb_clf.predict(X_test_clf)))
print("Feature importances:", gb_clf.feature_importances_)

PartialDependenceDisplay.from_estimator(gb_clf, X_train_clf, features=[0, 1])
plt.title("Gradient Boosting - Partial Dependence (clasificación)")
plt.show()

print("\n-- Gradient Boosting Regresión --")
print("R2:                ", r2_score(y_test_reg, gb_reg.predict(X_test_reg)))
print("Feature importances:", gb_reg.feature_importances_)

# =============================================================================
# ADABOOST
# =============================================================================
ada_clf = AdaBoostClassifier(random_state=42).fit(X_train_clf, y_train_clf)
ada_reg = AdaBoostRegressor(random_state=42).fit(X_train_reg, y_train_reg)

print("\n-- AdaBoost Clasificación --")
print("Accuracy:          ", accuracy_score(y_test_clf, ada_clf.predict(X_test_clf)))
print("Feature importances:", ada_clf.feature_importances_)
print("Pesos estimadores: ", ada_clf.estimator_weights_)   # peso de cada árbol en el ensemble

print("\n-- AdaBoost Regresión --")
print("R2:                ", r2_score(y_test_reg, ada_reg.predict(X_test_reg)))
print("Feature importances:", ada_reg.feature_importances_)

# =============================================================================
# BAGGING
# =============================================================================
bag_clf = BaggingClassifier(random_state=42).fit(X_train_clf, y_train_clf)
bag_reg = BaggingRegressor(random_state=42).fit(X_train_reg, y_train_reg)

print("\n-- Bagging Clasificación --")
print("Accuracy:          ", accuracy_score(y_test_clf, bag_clf.predict(X_test_clf)))

perm = permutation_importance(bag_clf, X_test_clf, y_test_clf)
print("Permutation import.:", perm.importances_mean)  # Bagging no tiene feature_importances_, usamos permutation

plot_tree(bag_clf.estimators_[0], max_depth=2)
plt.title("Bagging - Primer árbol (clasificación)")
plt.show()

print("\n-- Bagging Regresión --")
print("R2:                ", r2_score(y_test_reg, bag_reg.predict(X_test_reg)))

perm = permutation_importance(bag_reg, X_test_reg, y_test_reg)
print("Permutation import.:", perm.importances_mean)






from catboost import CatBoostClassifier, CatBoostRegressor

# =============================================================================
# CATBOOST
# =============================================================================
cat_clf = CatBoostClassifier(random_state=42, verbose=0).fit(X_train_clf, y_train_clf)
cat_reg = CatBoostRegressor(random_state=42, verbose=0).fit(X_train_reg, y_train_reg)

print("\n-- CatBoost Clasificación --")
print("Accuracy:          ", accuracy_score(y_test_clf, cat_clf.predict(X_test_clf)))
print("Feature importances:", cat_clf.get_feature_importance())  # método propio, no feature_importances_

perm = permutation_importance(cat_clf, X_test_clf, y_test_clf)
print("Permutation import.:", perm.importances_mean)

PartialDependenceDisplay.from_estimator(cat_clf, X_train_clf, features=[0, 1])
plt.title("CatBoost - Partial Dependence (clasificación)")
plt.show()

print("\n-- CatBoost Regresión --")
print("R2:                ", r2_score(y_test_reg, cat_reg.predict(X_test_reg)))
print("Feature importances:", cat_reg.get_feature_importance())
