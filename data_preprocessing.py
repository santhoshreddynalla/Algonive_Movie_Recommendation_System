# =============================================================================
# data_preprocessing.py
# Movie Recommendation System - Data Preprocessing Module
# =============================================================================
# This module handles all data loading, cleaning, and preparation tasks.
# It works with the MovieLens dataset (movies.csv and ratings.csv).
# =============================================================================

import pandas as pd
import numpy as np
import os
import re

# ─────────────────────────────────────────────
# SAMPLE DATA GENERATOR
# (Used when real MovieLens data is not present)
# ─────────────────────────────────────────────

def generate_sample_data():
    """
    Generate realistic sample movie and ratings data for demonstration.
    This mirrors the MovieLens dataset format exactly.
    
    Returns:
        tuple: (movies_df, ratings_df) as pandas DataFrames
    """
    print("📦 Generating sample MovieLens-style dataset...")

    # ── Sample Movies ──────────────────────────────────────────────────────
    movies_data = {
        'movieId': list(range(1, 51)),
        'title': [
            "The Shawshank Redemption (1994)", "The Godfather (1972)",
            "The Dark Knight (2008)", "Schindler's List (1993)",
            "Pulp Fiction (1994)", "The Lord of the Rings: The Return of the King (2003)",
            "Forrest Gump (1994)", "Fight Club (1999)",
            "Inception (2010)", "The Matrix (1999)",
            "Goodfellas (1990)", "The Silence of the Lambs (1991)",
            "Interstellar (2014)", "The Lion King (1994)",
            "Avengers: Endgame (2019)", "Toy Story (1995)",
            "The Prestige (2006)", "Memento (2000)",
            "Parasite (2019)", "Joker (2019)",
            "1917 (2019)", "Spider-Man: Into the Spider-Verse (2018)",
            "Get Out (2017)", "Mad Max: Fury Road (2015)",
            "The Grand Budapest Hotel (2014)", "Whiplash (2014)",
            "Gone Girl (2014)", "The Social Network (2010)",
            "Django Unchained (2012)", "The Revenant (2015)",
            "La La Land (2016)", "Moonlight (2016)",
            "Blade Runner 2049 (2017)", "Dunkirk (2017)",
            "Baby Driver (2017)", "Logan (2017)",
            "John Wick (2014)", "Mission: Impossible – Fallout (2018)",
            "Avengers: Infinity War (2018)", "Black Panther (2018)",
            "Wonder Woman (2017)", "Thor: Ragnarok (2017)",
            "Doctor Strange (2016)", "Ant-Man (2015)",
            "Guardians of the Galaxy (2014)", "Captain America: Civil War (2016)",
            "Iron Man (2008)", "The Avengers (2012)",
            "Captain Marvel (2019)", "Shang-Chi (2021)"
        ],
        'genres': [
            "Drama", "Crime|Drama", "Action|Crime|Drama", "Biography|Drama|History",
            "Crime|Drama", "Action|Adventure|Drama", "Drama|Romance", "Drama|Thriller",
            "Action|Adventure|Sci-Fi", "Action|Sci-Fi", "Biography|Crime|Drama",
            "Crime|Drama|Thriller", "Adventure|Drama|Sci-Fi", "Animation|Adventure|Drama",
            "Action|Adventure|Sci-Fi", "Animation|Adventure|Comedy",
            "Drama|Mystery|Sci-Fi", "Mystery|Thriller",
            "Comedy|Drama|Thriller", "Crime|Drama|Thriller",
            "Action|Drama|War", "Animation|Action|Adventure",
            "Horror|Mystery|Thriller", "Action|Adventure|Sci-Fi",
            "Comedy|Drama|Romance", "Drama|Music",
            "Drama|Mystery|Thriller", "Biography|Drama",
            "Drama|Western", "Adventure|Biography|Drama",
            "Comedy|Drama|Music|Romance", "Drama",
            "Drama|Sci-Fi|Thriller", "Action|Drama|History|War|Thriller",
            "Action|Crime|Music", "Action|Drama|Sci-Fi",
            "Action|Crime|Thriller", "Action|Adventure|Thriller",
            "Action|Adventure|Sci-Fi", "Action|Adventure|Sci-Fi",
            "Action|Adventure|Fantasy|War", "Action|Adventure|Comedy|Sci-Fi",
            "Action|Adventure|Fantasy|Sci-Fi", "Action|Adventure|Comedy|Sci-Fi",
            "Action|Adventure|Comedy|Sci-Fi", "Action|Adventure|Sci-Fi",
            "Action|Adventure|Sci-Fi", "Action|Adventure|Sci-Fi",
            "Action|Adventure|Sci-Fi", "Action|Adventure|Fantasy|Sci-Fi"
        ]
    }

    movies_df = pd.DataFrame(movies_data)

    # ── Sample Ratings ─────────────────────────────────────────────────────
    np.random.seed(42)
    n_ratings = 2000
    ratings_data = {
        'userId':   np.random.randint(1, 201, n_ratings),
        'movieId':  np.random.randint(1, 51,  n_ratings),
        'rating':   np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5,
                                       4.0, 4.5, 5.0],
                                     n_ratings,
                                     p=[0.02, 0.03, 0.05, 0.05, 0.10,
                                        0.15, 0.25, 0.20, 0.15]),
        'timestamp': np.random.randint(800000000, 1600000000, n_ratings)
    }
    ratings_df = pd.DataFrame(ratings_data).drop_duplicates(
        subset=['userId', 'movieId']
    )

    print(f"✅ Generated {len(movies_df)} movies and {len(ratings_df)} ratings.")
    return movies_df, ratings_df


# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────

def load_data(movies_path='data/movies.csv', ratings_path='data/ratings.csv'):
    """
    Load movies and ratings from CSV files (MovieLens format).
    Falls back to sample data if files are not found.

    Args:
        movies_path  (str): Path to movies.csv
        ratings_path (str): Path to ratings.csv

    Returns:
        tuple: (movies_df, ratings_df)
    """
    try:
        if os.path.exists(movies_path) and os.path.exists(ratings_path):
            print(f"📂 Loading data from {movies_path} and {ratings_path}...")
            movies_df  = pd.read_csv(movies_path)
            ratings_df = pd.read_csv(ratings_path)
            print(f"✅ Loaded {len(movies_df)} movies and {len(ratings_df)} ratings.")
        else:
            print("⚠️  Dataset files not found. Using built-in sample data.")
            movies_df, ratings_df = generate_sample_data()
    except Exception as e:
        print(f"❌ Error loading data: {e}. Falling back to sample data.")
        movies_df, ratings_df = generate_sample_data()

    return movies_df, ratings_df


# ─────────────────────────────────────────────
# DATA CLEANING
# ─────────────────────────────────────────────

def clean_movies(movies_df):
    """
    Clean and enrich the movies DataFrame.

    Steps:
      1. Drop duplicates and rows with missing titles/genres.
      2. Extract release year from the title string.
      3. Strip the year from the display title.
      4. Replace pipe-separated genres with a clean space-separated string.

    Args:
        movies_df (pd.DataFrame): Raw movies DataFrame

    Returns:
        pd.DataFrame: Cleaned movies DataFrame
    """
    df = movies_df.copy()
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['title', 'genres'], inplace=True)

    # Extract year: match "(YYYY)" pattern at end of title
    df['year'] = df['title'].str.extract(r'\((\d{4})\)$')

    # Clean title: remove the trailing "(YYYY)"
    df['clean_title'] = df['title'].str.replace(r'\s*\(\d{4}\)\s*$', '', regex=True).str.strip()

    # Replace pipe separators with spaces (for TF-IDF processing)
    df['genres_clean'] = df['genres'].str.replace('|', ' ', regex=False)

    # Remove entries with no genre info
    df = df[df['genres'] != '(no genres listed)']

    print(f"✅ Movies cleaned: {len(df)} records remaining.")
    return df.reset_index(drop=True)


def clean_ratings(ratings_df):
    """
    Clean the ratings DataFrame.

    Steps:
      1. Drop duplicates.
      2. Remove out-of-range ratings.
      3. Keep only users who have rated at least 5 movies.

    Args:
        ratings_df (pd.DataFrame): Raw ratings DataFrame

    Returns:
        pd.DataFrame: Cleaned ratings DataFrame
    """
    df = ratings_df.copy()
    df.drop_duplicates(subset=['userId', 'movieId'], inplace=True)
    df = df[(df['rating'] >= 0.5) & (df['rating'] <= 5.0)]

    # Keep active users (rated ≥ 5 movies)
    user_counts = df['userId'].value_counts()
    active_users = user_counts[user_counts >= 5].index
    df = df[df['userId'].isin(active_users)]

    print(f"✅ Ratings cleaned: {len(df)} records | "
          f"{df['userId'].nunique()} users | "
          f"{df['movieId'].nunique()} unique movies.")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────

def compute_average_ratings(ratings_df, movies_df):
    """
    Compute per-movie average rating and rating count,
    then merge back into the movies DataFrame.

    Args:
        ratings_df (pd.DataFrame): Cleaned ratings
        movies_df  (pd.DataFrame): Cleaned movies

    Returns:
        pd.DataFrame: movies_df with 'avg_rating' and 'rating_count' columns
    """
    avg = (ratings_df.groupby('movieId')['rating']
                      .agg(avg_rating='mean', rating_count='count')
                      .reset_index())
    avg['avg_rating'] = avg['avg_rating'].round(2)

    # Remove old columns if they already exist
    movies_df = movies_df.drop(
        columns=['avg_rating', 'rating_count'],
        errors='ignore'
    )

    merged = movies_df.merge(avg, on='movieId', how='left')

    merged['avg_rating'] = merged['avg_rating'].fillna(0)
    merged['rating_count'] = merged['rating_count'].fillna(0).astype(int)

    return merged


def create_content_features(movies_df):
    """
    Build a combined text feature column used by the TF-IDF vectoriser.

    The feature string repeats genres for extra weight and appends the
    clean title so title words also influence similarity.

    Args:
        movies_df (pd.DataFrame): Cleaned movies DataFrame (with genres_clean)

    Returns:
        pd.DataFrame: DataFrame with 'content_features' column
    """
    df = movies_df.copy()

    def build_feature(row):
        # Repeat genres to give them higher weight relative to title words
        genres_weighted = ' '.join(
            [row['genres_clean']] * 3
        ) if pd.notna(row.get('genres_clean')) else ''

        title_words = row.get('clean_title', row['title'])
        return f"{genres_weighted} {title_words}".strip().lower()

    df['content_features'] = df.apply(build_feature, axis=1)
    return df


# ─────────────────────────────────────────────
# EDA HELPERS
# ─────────────────────────────────────────────

def get_eda_stats(movies_df, ratings_df):
    """
    Compute basic Exploratory Data Analysis statistics.

    Returns a dict with keys:
      total_movies, total_ratings, total_users,
      avg_rating, rating_distribution (Series),
      top_genres (Series), top_rated_movies (DataFrame)
    """
    stats = {
        'total_movies':  len(movies_df),
        'total_ratings': len(ratings_df),
        'total_users':   ratings_df['userId'].nunique(),
        'avg_rating':    round(ratings_df['rating'].mean(), 2),
    }

    # Rating distribution
    stats['rating_distribution'] = ratings_df['rating'].value_counts().sort_index()

    # Genre frequency (explode pipe-separated genre strings)
    if 'genres' in movies_df.columns:
        all_genres = (movies_df['genres']
                      .str.split('|')
                      .explode()
                      .str.strip()
                      .value_counts())
        stats['top_genres'] = all_genres.head(10)
    else:
        stats['top_genres'] = pd.Series(dtype=int)

    # Top-rated movies (min 3 ratings)
    merged = compute_average_ratings(ratings_df, movies_df)
    stats['top_rated_movies'] = (
        merged[merged['rating_count'] >= 3]
        .sort_values('avg_rating', ascending=False)
        [['title', 'genres', 'avg_rating', 'rating_count']]
        .head(10)
    )

    return stats


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def preprocess_pipeline(movies_path='data/movies.csv', ratings_path='data/ratings.csv'):
    """
    Run the full preprocessing pipeline and return analysis-ready DataFrames.

    Args:
        movies_path  (str): Path to movies.csv
        ratings_path (str): Path to ratings.csv

    Returns:
        tuple: (movies_df, ratings_df, eda_stats)
            movies_df  – fully cleaned and feature-enriched movies
            ratings_df – cleaned ratings
            eda_stats  – dict from get_eda_stats()
    """
    print("\n" + "="*55)
    print("   MOVIE RECOMMENDATION SYSTEM – DATA PREPROCESSING")
    print("="*55)

    # 1. Load
    movies_raw, ratings_raw = load_data(movies_path, ratings_path)

    # 2. Clean
    movies_df  = clean_movies(movies_raw)
    ratings_df = clean_ratings(ratings_raw)

    # 3. Enrich
    movies_df = compute_average_ratings(ratings_df, movies_df)
    movies_df = create_content_features(movies_df)

    # 4. EDA stats
    eda_stats = get_eda_stats(movies_df, ratings_df)

    print("\n📊 EDA Summary:")
    print(f"   Total Movies  : {eda_stats['total_movies']}")
    print(f"   Total Ratings : {eda_stats['total_ratings']}")
    print(f"   Total Users   : {eda_stats['total_users']}")
    print(f"   Avg Rating    : {eda_stats['avg_rating']}")
    print("\n✅ Preprocessing complete.\n")

    return movies_df, ratings_df, eda_stats


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    movies, ratings, stats = preprocess_pipeline()
    print("Sample movies data:")
    print(movies[['title', 'genres', 'avg_rating', 'rating_count']].head(10))
    print("\nTop-rated movies:")
    print(stats['top_rated_movies'])
