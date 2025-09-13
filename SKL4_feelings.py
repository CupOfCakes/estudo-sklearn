import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

data = {
    "text": [
        "Eu adorei o filme, foi incrível!",
        "Esse produto é horrível, não recomendo.",
        "Tive um ótimo atendimento no restaurante.",
        "Nunca mais compro aqui, péssima experiência.",
        "Estou muito satisfeito com o serviço.",
        "Horrível! Perdi meu tempo.",
        "Que ótimo, estou super feliz com o resultado!",
        "Não gostei nada disso, foi uma decepção."
    ],
    "sentiment": [1, 0, 1, 0, 1, 0, 1, 0]  # 1 = Positivo, 0 = Negativo
}

dataframe = pd.DataFrame(data)

x = dataframe["text"]
y = dataframe["sentiment"]

vectorizer = CountVectorizer()
x_vectorizer = vectorizer.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x_vectorizer, y, test_size=0.5, random_state=42, stratify=y)

model = LogisticRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

new_texts = ["A experiência foi ótima!", "Que horrível! Me arrependi."]
new_vectorizer = vectorizer.transform(new_texts)
predicts = model.predict(new_vectorizer)

for text, pred in zip(new_texts, predicts):
    feeling = "Positivo" if pred == 1 else "Negativo"
    print(f"text: {text} | feeling: {feeling}")

