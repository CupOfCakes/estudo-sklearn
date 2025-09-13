import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

#np.random.seed(42)
num_samples = 100

data = {
    "TV_Ad_Spend": np.random.uniform(500, 1500, num_samples),
    "Radio_Ad_Spend": np.random.uniform(200, 800, num_samples),
    "Internet_Ad_Spend": np.random.uniform(300, 1000, num_samples),
    "Price": np.random.uniform(10, 50, num_samples),
    "Sales": np.random.uniform(20, 50, num_samples)
}

df = pd.DataFrame(data)

df["Sales"] = (
    0.05 * df["TV_Ad_Spend"] +
    0.03 * df["Radio_Ad_Spend"] +
    0.02 * df["Internet_Ad_Spend"] +
    5 * df["Price"] +
    np.random.normal(0, 10, num_samples)
)

x = df[["TV_Ad_Spend", "Radio_Ad_Spend", "Internet_Ad_Spend", "Price"]]
y = df["Sales"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.5, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"R2 Score: {r2:.2f}")

# Visualizando os resultados
plt.scatter(y_test, y_pred, color="blue", label="Previsões")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linestyle="--", label="Ideal")
plt.xlabel("Vendas Reais")
plt.ylabel("Vendas Previstos")
plt.title("Vendas Reais vs Previstos")
plt.legend()
plt.show()
