import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

np.random.seed(42)
num_students = 100

data = {
    "hours_studied": np.random.randint(1, 10, num_students),
    "presence": np.random.randint(75, 100, num_students),
    "participation": np.random.randint(0, 10, num_students),
    "final_grade": np.random.randint(0, 100, num_students)
}

dataframe = pd.DataFrame(data)

dataframe["final_grade"] = (
    dataframe["hours_studied"] * 5 +
    dataframe["presence"] * 0.4 +
    dataframe["participation"] * 3 +
    np.random.normal(0, 10, num_students)
)

x = dataframe[["hours_studied", "presence", "participation"]]
y = dataframe[["final_grade"]]


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.5, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)
y_prev = model.predict(x_test)

mae = mean_absolute_error(y_test, y_prev)
r2 = r2_score(y_test, y_prev)

print(f"MAE: {mae}")
print(f"R2 SCORE: {r2}")

plt.scatter(x_test["hours_studied"], y_test, color="blue", label="Dados reais")
plt.scatter(x_test["hours_studied"], y_prev, color="red", label="Previsões")
plt.xlabel("hours_studied")
plt.ylabel("final_grade")
plt.legend()
plt.title("Predicting Grades based on Hours Studied")
plt.show()
