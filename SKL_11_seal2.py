import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Criando uma série temporal fictícia
np.random.seed(42)  # Para resultados consistentes
dates = pd.date_range(start="2024-01-01", end="2024-12-31", freq="D")
sales = np.random.randint(100, 200, size=len(dates)) + (np.sin(np.linspace(0, 3 * np.pi, len(dates))) * 20).astype(int)

# Criando o dataframe
data = pd.DataFrame({
    "Data": dates,
    "Vendas": sales
})

data["Ano"] = data["Data"].dt.year
data["Mês"] = data["Data"].dt.month
data["Dia"] = data["Data"].dt.day

x = data[["Ano", "Mês", "Dia"]]
y = data["Vendas"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.5, random_state=42)

model = RandomForestRegressor(random_state=42)
model.fit(x_train, y_train)
y_pred = model.predict(x_train)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

#GRAFICO
x_test_sorted = x_test.sort_index()
y_test_sorted = y_test.loc[x_test_sorted.index]
y_pred_sorted = pd.Series(y_pred, index=x_test_sorted.index)
print(x_test_sorted.columns)

# Criando o gráfico
plt.figure(figsize=(10, 6))
plt.plot(x_test_sorted["Mês"], y_test_sorted, label="Vendas Reais", marker='o')
plt.plot(x_test_sorted["Mês"], y_pred_sorted, label="Vendas Previstas", marker='x')

plt.title("Vendas Reais vs Previstas")
plt.xlabel("Data")
plt.ylabel("Vendas")
plt.legend()
plt.grid()
plt.show()


