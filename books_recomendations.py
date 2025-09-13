import pandas as pd

data = {
    "title": ["The Great Gatsby", "1984", "To Kill a Mockingbird", "Moby Dick", "Pride and Prejudice",
              "The Catcher in the Rye", "War and Peace", "Crime and Punishment", "The Hobbit", "Brave New World"],
    "authors": ["F. Scott Fitzgerald", "George Orwell", "Harper Lee", "Herman Melville", "Jane Austen",
                "J.D. Salinger", "Leo Tolstoy", "Fyodor Dostoevsky", "J.R.R. Tolkien", "Aldous Huxley"],
    "average_rating": [3.91, 4.17, 4.28, 3.49, 4.26, 3.80, 4.11, 4.21, 4.27, 3.99],
    "genres": ["Classics, Fiction", "Classics, Dystopian", "Classics, Fiction", "Classics, Adventure", "Classics, Romance",
               "Classics, Fiction", "Classics, Historical Fiction", "Classics, Crime", "Fantasy, Adventure", "Classics, Dystopian"]
}

books = pd.DataFrame(data)
books.to_csv("books.csv", index=False)


def recommend_books(genre, min_rating=4.0, num_recommendations=3):
    filtered_books = books[(books["genres"].str.contains(genre, case=False, na=False)) &
                           (books["average_rating"] >= min_rating)]

    filtered_books = filtered_books.sort_values(by="average_rating", ascending=False)

    print(f"\nLivros recomendados do genero '{genre}' com classificação minima {min_rating}:\n")

    for _, book in filtered_books.head(num_recommendations).iterrows():
        print(f"- {book['title']} by {book['authors']} (rating: {book['average_rating']})")


user_genre = input("Qual gênero de livro você gosta? ")
user_rating = float(input("Qual a classificação mínima desejada? "))
recommend_books(user_genre, user_rating)
