from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

#baixa a database
database = fetch_california_housing(as_frame=True)

#separa as variaveis independentes(data) e dependentes(target)
data = database['data']
target = database['target']

print(data.columns)

# f(x,y): x e a variavel independente analisada e y o resultado
x = data[['MedInc']] #[[ ]] torna o dataframe bidimensional
y = target

# treina a IA com base nos valores de x e y
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#cria um modelo de regressão linear, treina e faz as previsões
model = LinearRegression()
model.fit(x_train, y_train)
y_prev = model.predict(x_test)

#mae mede o erro nas previsões e r2 a variação
mae = mean_absolute_error(y_test, y_prev)
r2 = r2_score(y_test, y_prev)

print(f"MAE: {mae}")
print(f"R2 SCORE: {r2}")

