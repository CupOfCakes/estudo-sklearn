import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

# Carregar o dataset
dataframe = pd.read_csv("netflix_titles.csv")

# Criar uma nova coluna combinando título e descrição
dataframe["combined"] = dataframe["title"].fillna("") + " " + dataframe["description"].fillna("")

# Criar a matriz TF-IDF baseada na coluna combinada
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(dataframe["combined"])

def recommend_movies(input_text, num_recommendations=3):
    # Vetorizar o texto de entrada
    input_vec = vectorizer.transform([input_text])
    # Calcular a similaridade
    similarity_score = cosine_similarity(input_vec, tfidf_matrix)
    # Obter os índices dos filmes mais similares
    similar_movies = similarity_score.argsort()[0][::-1][:num_recommendations]

    print("Você pode gostar de:")
    for idx in similar_movies:
        print(f"- {dataframe['title'].iloc[idx]}")

# Entrada do usuário
user_input = input("Digite o nome ou uma descrição do filme: ")
recommend_movies(user_input, 15)
