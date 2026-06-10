import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Combine text fields
movies["content"] = movies["genre"] + " " + movies["description"]

# Convert text to numerical vectors
vectorizer = TfidfVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(movies["content"])

# Calculate similarity
similarity = cosine_similarity(matrix)

def recommend(movie_title):
    movie_title = movie_title.lower()

    try:
        idx = movies[movies["title"].str.lower() == movie_title].index[0]

        scores = list(enumerate(similarity[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)

        print("\nRecommended Movies:\n")

        count = 0
        for movie in scores[1:]:
            print(movies.iloc[movie[0]]["title"])
            count += 1

            if count == 5:
                break

    except:
        print("Movie not found in dataset.")

print("=== Movie Recommendation System ===")
movie_name = input("Enter a movie title: ")

recommend(movie_name)