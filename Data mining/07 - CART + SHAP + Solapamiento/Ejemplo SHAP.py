

from sklearn.ensemble import RandomForestRegressor 
import shap
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
columns = ["Sex", "Length", "Diameter", "Height", "WholeWeight", "ShuckedWeight", "VisceraWeight", "ShellWeight", "Rings"]
abalone_data = pd.read_csv(url, header=None, names=columns)

# Data preprocessing
X = abalone_data.drop("Rings", axis=1)
y = abalone_data["Rings"]
X = pd.get_dummies(X, columns=["Sex"], drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Explain model predictions using SHAP
explainer = shap.Explainer(model)
shap_values = explainer(X_test)

# Visualize the first prediction's explanation with a waterfall plot
shap.plots.waterfall(shap_values[0])

shap.plots.beeswarm(shap_values)


shap.summary_plot(shap_values.values, X_test)


shap.plots.bar(shap_values)

shap.summary_plot(shap_values.values, X_test, plot_type="bar")


shap.plots.scatter(shap_values[:, "ShellWeight"], color=shap_values)

shap.dependence_plot("WholeWeight", shap_values.values, X_test)


# Convertimos SHAP values a DataFrame
shap_df = pd.DataFrame(shap_values.values, columns=X_test.columns)
sns.heatmap(shap_df, cmap="coolwarm", center=0)
plt.title("SHAP Values Heatmap")
plt.xlabel("Features")
plt.ylabel("Observations")
plt.show()

