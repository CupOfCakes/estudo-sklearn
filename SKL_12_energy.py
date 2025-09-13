import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("energy_consumption.csv", on_bad_lines="skip")

x = data[["Hora", "Temperatura", "Umidade", "Vento"]]
y = data["Consumo"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = DecisionTreeRegressor(random_state=42, max_depth=9, min_samples_split=10, min_samples_leaf=2)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
scores = cross_val_score(model, x, y, cv=5, scoring="neg_mean_squared_error")

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")
print(f"Cross-validated MSE: {-scores.mean():.2f}")


'''param_grid = {
    "max_depth": range(1, 20),
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}
grid_search = GridSearchCV(model, param_grid, cv=5, scoring="neg_mean_squared_error")
grid_search.fit(x_train, y_train)
print("Melhores parâmetros:", grid_search.best_params_)'''


residuals = y_test - y_pred
plt.figure(figsize=(10, 6))
plt.scatter(y_test, residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel("Valores Reais")
plt.ylabel("Resíduos")
plt.title("Gráfico de Resíduos")
plt.grid()
plt.show()


'''plt.figure(figsize=(12, 8))
plot_tree(model, feature_names=["Hora", "Temperatura", "Umidade", "Vento"], filled=True)
plt.show()'''

#Melhor profundidade: 6
'''param_grid = {"max_depth": range(1, 20)}
grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error')
grid_search.fit(x_train, y_train)

print(f"Melhor profundidade: {grid_search.best_params_['max_depth']}")'''
