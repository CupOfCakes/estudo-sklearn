import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

data = {
    "Preço": [100, 200, 150, 300, 80, 90, 220, 400],
    "Avaliação": [4.5, 3.0, 4.0, 2.5, 5.0, 4.8, 3.2, 2.0],
    "Desconto": [10, 5, 20, 0, 30, 25, 10, 0],
    "Compra": ["sim", "não", "sim", "não", "sim", "sim", "não", "não"]
}
dataframe = pd.DataFrame(data)

x = dataframe[["Preço", "Avaliação", "Desconto"]]
y = dataframe["Compra"]

model = DecisionTreeClassifier(random_state=42)
model.fit(x, y)

plt.figure(figsize=(12, 8))
plot_tree(model, feature_names=["Preço", "Avaliação", "Desconto"], class_names=model.classes_, filled=True)
plt.show()
# avaliação <=3.6, significa q se a avaliação for menor ou igual a 3.6 sera FALSE
# gini = 0.5, metade dos valores dados são TRUE
# sample, quantidade de dados
# value = [4, 4] quatidade de TRUE e FALSE
# class=não, a maioria dos dados são FALSE, esse e o padrão q aparece pq o dataset esta balanceado

novos_dados = pd.DataFrame({
    "Preço": [250, 120],
    "Avaliação": [4.1, 3.9],
    "Desconto": [15, 10]
})

predicoes = model.predict(novos_dados)
print(predicoes)
