import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = pd.read_csv("games.csv", on_bad_lines="skip")

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(data["description"])

one_hot = data["tags"].str.get_dummies(sep=",")
data_tag = pd.concat([data, one_hot], axis=1)


def recommend_games(user_tag, user_description, num_recommendations=3):
    while user_tag.strip().capitalize() not in data_tag.columns:
        print(f"Tag '{user_tag.strip()}' não encontrada. Escolha uma das seguintes tags disponíveis:")
        print(", ".join(one_hot.columns))  # Lista todas as tags disponíveis
        user_tag = input("What is your favorite game type?(In our dataset): ").strip().capitalize()

    input_vec = vectorizer.transform([user_description])
    similar_score = cosine_similarity(input_vec, tfidf_matrix)
    similar_game = similar_score.argsort()[0][::-1]
    filtered_games = data_tag[data_tag[user_tag] == 1]
    similar_filtered_games = [idx for idx in similar_game if idx in filtered_games.index]

    recommendations = similar_filtered_games[:num_recommendations]

    print("Você pode gostar de:")
    for idx in recommendations:
        print(f"- {data['title'].iloc[idx]}")


#recommend_games(user_tag="Ablubla", user_description="", num_recommendations=3)
user_tag = input("What is your favorite game type?: ")
user_description = input("Describe your type of game: ")
recommend_games(user_tag, user_description)
