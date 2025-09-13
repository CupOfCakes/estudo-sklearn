import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

data = {
    "text": [
        "O presidente anunciou novas medidas econômicas.",
        "O jogador marcou um gol incrível na partida de ontem.",
        "O filme mais esperado do ano finalmente foi lançado.",
        "Um novo smartphone foi anunciado pela marca famosa.",
        "O congresso debateu mudanças na lei trabalhista.",
        "O time venceu o campeonato após uma disputa acirrada.",
        "A série de TV bateu recordes de audiência.",
        "Cientistas descobriram uma nova partícula subatômica."
    ],
    "category": ["Política", "Esporte", "Entretenimento", "Tecnologia",
                 "Política", "Esporte", "Entretenimento", "Tecnologia"]
}
df = pd.DataFrame(data)

x = df["text"]
y = df["category"]

vectorizer = CountVectorizer()
x_vectorized = vectorizer.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x_vectorized, y, test_size=0.5, random_state=42, stratify=y)

model = LogisticRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

feature_names = vectorizer.get_feature_names_out()
top_words = model.coef_.argsort()[0, -10:]
print("Top palavras para a categoria:", [feature_names[i] for i in top_words])


print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

new_text = ["Uma nova tecnologia promete revolucionar o mercado."]
new_vectorized = vectorizer.transform(new_text)
predicted_category = model.predict(new_vectorized)
print(f"Categoria prevista: {predicted_category[0]}")


